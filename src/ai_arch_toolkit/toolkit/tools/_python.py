"""Safe Python REPL — sandboxed code execution via AST walking.

Parses Python code into an AST (abstract syntax tree), then walks each node
recursively. Only explicitly whitelisted node types are evaluated. Any
unrecognized node is rejected — the code never reaches Python's eval/exec.

Behaves like a Jupyter cell: captures all print() output AND auto-displays
the last expression value.

Supported:
    - Literals: int, float, str, bool, None, list, tuple, dict, set
    - Arithmetic: +, -, *, /, //, %, **
    - Bitwise: &, |, ^, <<, >>
    - Boolean: and, or, not
    - Comparison: ==, !=, <, <=, >, >=, in, not in, is, is not
    - Collections: [1,2,3], (1,2), {"a": 1}, {1,2,3}
    - Indexing/slicing: items[0], items[1:3], items[-1]
    - Comprehensions: [x for x in items if x > 2]
    - Ternary: x if cond else y
    - Assignment: x = 5, a, b = b, a
    - Augmented assignment: x += 1, x -= 2
    - Multi-line: statements separated by newlines, last expression is result
    - For loops: for x in items: ...
    - If/elif/else: if cond: ... elif: ... else: ...
    - Safe string methods: .split, .join, .replace, .upper, .lower, .strip,
      .lstrip, .rstrip, .startswith, .endswith, .count, .find, .index,
      .isdigit, .isalpha, .isalnum, .title, .capitalize, .swapcase, .zfill,
      .center, .ljust, .rjust
    - Safe list methods: .append, .extend, .insert, .pop, .remove, .copy,
      .index, .count, .reverse, .sort
    - Safe dict methods: .keys, .values, .items, .get, .pop, .update, .copy
    - Whitelisted functions: len, sorted, reversed, sum, min, max, abs, round,
      range, enumerate, zip, all, any, int, float, str, bool, list, tuple,
      set, dict, type, isinstance, ord, chr, map, filter, print, hash,
      gcd, lcm, isqrt, factorial, comb, perm
    - The modules re (findall, match, search, split, sub) and math (all of it), already there

Blocked:
    - Imports (import, from...import)
    - Dangerous attribute access (x.__class__, x.__dict__)
    - exec/eval/compile/open/__import__/globals/locals/getattr/setattr/delattr
    - f-strings
    - Walrus operator (:=)
    - Star expressions (*args, **kwargs)
    - While loops (infinite loop risk)
    - Class/function definitions
"""

from __future__ import annotations

import ast
import math
import operator
import re
import types
from collections.abc import Callable
from typing import Any

from ai_arch_toolkit.core import tool
from ai_arch_toolkit.core._tools._result import ToolFailure
from ai_arch_toolkit.toolkit.tools._output import Head, fit

# ---------------------------------------------------------------------------
# Whitelisted operations
# ---------------------------------------------------------------------------

_BINARY_OPS: dict[type, Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.BitAnd: operator.and_,
    ast.BitOr: operator.or_,
    ast.BitXor: operator.xor,
    ast.LShift: operator.lshift,
    ast.RShift: operator.rshift,
}

_UNARY_OPS: dict[type, Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
    ast.Not: operator.not_,
    ast.Invert: operator.invert,
}

_COMPARE_OPS: dict[type, Any] = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.In: lambda a, b: a in b,
    ast.NotIn: lambda a, b: a not in b,
    ast.Is: operator.is_,
    ast.IsNot: operator.is_not,
}

# Max values to prevent resource exhaustion. One operation refuses a result past them before it
# makes it: big integers and long texts are built in C, where no timeout stops them.
_MAX_RANGE = 10_000
_MAX_COLLECTION = 10_000
_MAX_POWER = 1000
_MAX_STATEMENTS = 100
_MAX_FOR_ITERATIONS = 10_000
_MAX_BITS = 300_000  # of an integer: some 90 000 digits
_MAX_ITEMS = 100_000  # of a list or tuple an operation makes
_MAX_CHARS = 1_000_000  # of a text one makes
_MAX_SHOWN = 1_000_000  # values, those inside others included, of what is printed


class _Refused(ValueError):
    """A program the sandbox will not run: a node, name, attribute or size it does not allow.

    Not an error of the program itself (``1/0``, an unknown name), which is its output.
    """


def _refuse_bits(bits: float) -> None:
    if bits > _MAX_BITS:
        raise _Refused(f"Number too large: over {_MAX_BITS} bits")


def _refuse_length(length: int, of: object) -> None:
    text = isinstance(of, str | bytes)
    if length > (_MAX_CHARS if text else _MAX_ITEMS):
        kind = "Text" if text else "Collection"
        raise _Refused(f"{kind} too large: {length}")


def _log2(number: float) -> float:
    """The bits of ``number!``."""
    return math.lgamma(number + 1) / math.log(2)


def _range(*args: Any) -> range:
    made = range(*args)
    size = (made.stop - made.start) // made.step
    if size > _MAX_RANGE:
        raise _Refused(f"range too large: {size}")
    return made


def _factorial(n: Any) -> int:
    if isinstance(n, int) and n > 1:
        _refuse_bits(_log2(n))
    return math.factorial(n)


def _comb(n: Any, k: Any) -> int:
    if isinstance(n, int) and isinstance(k, int) and 0 < k < n:
        fewer = min(k, n - k)
        _refuse_bits(min(_log2(n) - _log2(k) - _log2(n - k), fewer * math.log2(n)))
    return math.comb(n, k)


def _perm(n: Any, k: Any = None) -> int:
    if isinstance(n, int) and isinstance(k, int | None) and n > 1:
        _refuse_bits(min(_log2(n), (n if k is None else k) * math.log2(n)))
    return math.perm(n, k)


def _prod(values: Any, *, start: Any = 1) -> Any:
    factors = list(values)
    _refuse_bits(sum(v.bit_length() for v in (start, *factors) if isinstance(v, int)))
    return math.prod(factors, start=start)


def _sum(values: Any, /, start: Any = 0) -> Any:
    if isinstance(start, list | tuple):
        values = list(values)
        _refuse_length(
            len(start) + sum(len(v) for v in values if isinstance(v, list | tuple)), start
        )
    return sum(values, start)


def _type(value: Any) -> Any:
    kind = type(value)
    return _GUARDED_TYPES.get(kind, kind)


def _isinstance(value: Any, kinds: Any) -> bool:
    kinds = kinds if isinstance(kinds, tuple) else (kinds,)
    return isinstance(value, tuple(_REAL_TYPES.get(kind, kind) for kind in kinds))


# The types whose own call has no size limit, and the function the program gets for each: its name
# still works where a type is expected (``type(x) == range``, ``isinstance(x, range)``).
_GUARDED_TYPES: dict[Any, Any] = {range: _range, type: _type}
_REAL_TYPES: dict[Any, Any] = {guarded: kind for kind, guarded in _GUARDED_TYPES.items()}

_SAFE_FUNCTIONS: dict[str, Any] = {
    # types / constructors
    "int": int,
    "float": float,
    "str": str,
    "bool": bool,
    "list": list,
    "tuple": tuple,
    "set": set,
    "dict": dict,
    "type": _type,
    # collections
    "len": len,
    "sorted": sorted,
    "reversed": lambda x: list(reversed(x)),
    "sum": _sum,
    "min": min,
    "max": max,
    "abs": abs,
    "round": round,
    "range": _range,
    "enumerate": lambda x: list(enumerate(x)),
    "zip": lambda *a: list(zip(*a, strict=False)),
    "map": map,
    "filter": filter,
    # logic
    "all": all,
    "any": any,
    "isinstance": _isinstance,
    "hash": hash,
    # string
    "ord": ord,
    "chr": chr,
    # math
    "gcd": math.gcd,
    "lcm": math.lcm,
    "isqrt": math.isqrt,
    "factorial": _factorial,
    "comb": _comb,
    "perm": _perm,
}
# The math module, as the program reads it: its functions and its constants.
_MATH: dict[str, Any] = {
    name: value for name, value in vars(math).items() if not name.startswith("_")
} | {"factorial": _factorial, "comb": _comb, "perm": _perm, "prod": _prod}

# Safe methods that can be called on objects via attribute access
_SAFE_STR_METHODS: set[str] = {
    "split",
    "rsplit",
    "join",
    "replace",
    "upper",
    "lower",
    "strip",
    "lstrip",
    "rstrip",
    "startswith",
    "endswith",
    "count",
    "find",
    "rfind",
    "index",
    "rindex",
    "isdigit",
    "isalpha",
    "isalnum",
    "isnumeric",
    "isdecimal",
    "isspace",
    "isupper",
    "islower",
    "title",
    "capitalize",
    "swapcase",
    "zfill",
    "center",
    "ljust",
    "rjust",
    "partition",
    "rpartition",
    "removeprefix",
    "removesuffix",
    "encode",
}

_SAFE_LIST_METHODS: set[str] = {
    "append",
    "extend",
    "insert",
    "pop",
    "remove",
    "copy",
    "index",
    "count",
    "reverse",
    "sort",
    "clear",
}

_SAFE_DICT_METHODS: set[str] = {
    "keys",
    "values",
    "items",
    "get",
    "pop",
    "update",
    "copy",
    "clear",
    "setdefault",
}

_SAFE_SET_METHODS: set[str] = {
    "add",
    "remove",
    "discard",
    "pop",
    "clear",
    "copy",
    "union",
    "intersection",
    "difference",
    "symmetric_difference",
    "issubset",
    "issuperset",
    "isdisjoint",
}

# Dunder attributes that are NEVER accessible
_BLOCKED_ATTRS: set[str] = {
    "__class__",
    "__dict__",
    "__module__",
    "__bases__",
    "__subclasses__",
    "__init__",
    "__new__",
    "__del__",
    "__repr__",
    "__str__",
    "__getattr__",
    "__setattr__",
    "__delattr__",
    "__globals__",
    "__code__",
    "__closure__",
    "__func__",
    "__self__",
    "__builtins__",
    "__import__",
    "__loader__",
    "__spec__",
    "__mro__",
    "__reduce__",
    "__reduce_ex__",
}

# Functions that are NEVER callable
_BLOCKED_FUNCTIONS: set[str] = {
    "eval",
    "exec",
    "compile",
    "open",
    "__import__",
    "globals",
    "locals",
    "getattr",
    "setattr",
    "delattr",
    "hasattr",
    "vars",
    "dir",
    "breakpoint",
    "exit",
    "quit",
    "input",
    "memoryview",
    "bytearray",
    "classmethod",
    "staticmethod",
    "property",
    "super",
}

# What a cell shows at most: what it printed, then its value or its error (T09).
_MAX_OUTPUT = 20_000
_PRINT_LESS = (
    "the rest is not kept: run the code again printing less, e.g. a slice (print(rows[:50])) "
    "or a filter"
)


# ---------------------------------------------------------------------------
# What attribute access may reach: a safe method of a builtin value, or a re function
# ---------------------------------------------------------------------------


def _padded(name: str) -> Any:
    """``str.name`` (one that pads to a width), refusing a width past ``_MAX_CHARS``."""
    method = vars(str)[name]

    def pad(self: str, width: Any, *fill: Any) -> str:
        if isinstance(width, int):
            _refuse_length(width, self)
        return method(self, width, *fill)

    pad.__name__ = name
    return pad


def _join(self: str, parts: Any, /) -> str:
    parts = list(parts)
    size = sum(len(part) for part in parts if isinstance(part, str))
    _refuse_length(size + len(self) * max(len(parts) - 1, 0), self)
    return self.join(parts)


def _replace(self: str, old: Any, new: Any, /, count: Any = -1) -> str:
    if isinstance(old, str) and isinstance(new, str) and len(new) > len(old):
        _refuse_length(len(self) + self.count(old) * (len(new) - len(old)), self)
    return self.replace(old, new, count)


def _extend(self: list[Any], values: Any, /) -> None:
    values = list(values)
    _refuse_length(len(self) + len(values), self)
    self.extend(values)


_join.__name__, _replace.__name__, _extend.__name__ = "join", "replace", "extend"
# The methods one call of which can make a value far larger than what it is given.
_GUARDED_METHODS: dict[tuple[type, str], Any] = {
    **{(str, name): _padded(name) for name in ("center", "ljust", "rjust", "zfill")},
    (str, "join"): _join,
    (str, "replace"): _replace,
    (list, "extend"): _extend,
}

_METHODS: tuple[tuple[type, dict[str, Any]], ...] = tuple(
    (
        kind,
        {name: _GUARDED_METHODS.get((kind, name), vars(kind)[name]) for name in sorted(names)},
    )
    for kind, names in (
        (str, _SAFE_STR_METHODS),
        (list, _SAFE_LIST_METHODS),
        (dict, _SAFE_DICT_METHODS),
        (set, _SAFE_SET_METHODS),
        (tuple, {"count", "index"}),
        (bytes, {"decode"}),
    )
)
_RE_FUNCTIONS: dict[str, Any] = {
    name: vars(re)[name] for name in ("findall", "match", "search", "split", "sub")
}


def _method(owner: object, name: str) -> Any:
    """``owner.name`` when it is allowed (a bound safe method, a re function, or what math has),
    else ``None``."""
    if owner is re:
        return _RE_FUNCTIONS.get(name)
    if owner is math:
        return _MATH.get(name)
    for kind, methods in _METHODS:
        if isinstance(owner, kind) and name in methods:
            return methods[name].__get__(owner, kind)
    return None


# ---------------------------------------------------------------------------
# Scoped AST walker: a handler per allowed node (``_EXPRESSIONS``, ``_STATEMENTS``)
# ---------------------------------------------------------------------------

_SENTINEL = object()

_SUBSET = (
    "python_repl runs a safe subset of Python: no imports, while loops, function or class "
    "definitions, dunder attributes or f-strings, and bounded loops, ranges and collections"
)


def _shown(value: Any) -> str:
    """``str(value)``, refused when it holds more than ``_MAX_SHOWN`` values: a short program can
    nest a few lists into a text of gigabytes."""
    count, inside = 0, [value]
    while inside:
        held = inside.pop()
        if not isinstance(held, list | tuple | set | dict):
            continue
        count += len(held)
        if count > _MAX_SHOWN:
            raise _Refused(f"Too much to show: over {_MAX_SHOWN} values")
        inside += [*held, *held.values()] if isinstance(held, dict) else held
    return str(value)


def _said(error: Exception) -> str:
    """An error of the program, in words: Python's, but for those it says too little in."""
    if isinstance(error, KeyError):
        return f"no key {error}"
    if isinstance(error, MemoryError):
        return "out of memory"
    return str(error) or type(error).__name__


class _SafeEvaluator:
    """Evaluate AST nodes with a local scope for variable bindings."""

    def __init__(self) -> None:
        self._print_function = self._print
        self.scope: dict[str, Any] = {
            "True": True,
            "False": False,
            "None": None,
            "print": self._print_function,
        }
        # What the program prints: its start, and how much it printed in all.
        self.printed = Head(_MAX_OUTPUT + 1)
        self._last_expr_value: Any = None

    def _print(self, *args: Any, sep: str = " ", end: str = "\n") -> None:
        """Capture print output into buffer instead of real stdout."""
        self.printed.add(sep.join(map(_shown, args)) + end)

    def get_result(self, error: str | None = None) -> str:
        """What the cell shows: what it printed, then its last value or ``error``, within
        ``_MAX_OUTPUT`` characters."""
        after = Head(_MAX_OUTPUT + 1)
        if error is not None:
            after.add(f"Error: {error}")
        elif self._last_expr_value is not None:
            after.add(_shown(self._last_expr_value))
        printed, value = fit((self.printed, after), limit=_MAX_OUTPUT, rest=_PRINT_LESS)
        printed = printed.rstrip("\n")
        # Whether there is a value, not its length: an empty string shows as one.
        if error is None and self._last_expr_value is None:
            return printed or "None"
        return f"{printed}\n\n{value}" if printed else value

    def shown_output(self) -> str:
        """What the program printed, within ``_MAX_OUTPUT`` characters."""
        return fit((self.printed,), limit=_MAX_OUTPUT, rest=_PRINT_LESS)[0].rstrip("\n")

    def eval_node(self, node: ast.AST) -> Any:
        """Evaluate a parsed program: a module of statements, or one expression."""
        if isinstance(node, ast.Module):
            if len(node.body) > _MAX_STATEMENTS:
                raise _Refused(f"Too many statements: {len(node.body)}")
            self._run(node.body)
            return self._last_expr_value
        if isinstance(node, ast.Expression):
            self._last_expr_value = self._eval_expr(node.body)
            return self._last_expr_value
        return self._eval_expr(node)

    def _eval_expr(self, node: ast.AST) -> Any:
        """Evaluate an expression node with its handler; a node without one is refused."""
        handler = _EXPRESSIONS.get(type(node))
        if handler is None:
            raise _Refused(
                _REFUSALS.get(type(node), f"Unsupported expression: {type(node).__name__}")
            )
        return handler(self, node)

    def _exec_stmt(self, node: ast.AST) -> None:
        """Execute a statement node with its handler; a node without one is refused."""
        handler = _STATEMENTS.get(type(node))
        if handler is None:
            raise _Refused(f"Unsupported statement: {type(node).__name__}")
        handler(self, node)

    def _run(self, statements: list[ast.stmt]) -> None:
        for statement in statements:
            self._exec_stmt(statement)

    # --- statements -------------------------------------------------------

    def _expression_statement(self, node: ast.Expr) -> None:
        self._last_expr_value = self._eval_expr(node.value)

    def _assign_statement(self, node: ast.Assign) -> None:
        value = self._eval_expr(node.value)
        for target in node.targets:
            self._assign(target, value)

    def _augmented_assignment(self, node: ast.AugAssign) -> None:
        current = self._eval_expr(node.target)
        value = self._eval_expr(node.value)
        self._assign(node.target, _binary(node.op, current, value))

    def _for(self, node: ast.For) -> None:
        for count, item in enumerate(self._eval_expr(node.iter), 1):
            if count > _MAX_FOR_ITERATIONS:
                raise _Refused(f"For loop exceeded {_MAX_FOR_ITERATIONS} iterations")
            self._assign(node.target, item)
            self._run(node.body)
        self._run(node.orelse)

    def _if(self, node: ast.If) -> None:
        self._run(node.body if self._eval_expr(node.test) else node.orelse)

    def _pass(self, node: ast.Pass) -> None:
        """``pass`` does nothing."""

    def _delete(self, node: ast.Delete) -> None:
        for target in node.targets:
            if isinstance(target, ast.Name):
                self.scope.pop(target.id, None)
            elif isinstance(target, ast.Subscript):
                del self._eval_expr(target.value)[self._eval_expr(target.slice)]
            else:
                raise _Refused(f"Unsupported delete target: {type(target).__name__}")

    def _assign(self, target: ast.AST, value: Any) -> None:
        """Assign a value to a target (name, tuple, list, subscript)."""
        if isinstance(target, ast.Name):
            if target.id in _BLOCKED_FUNCTIONS:
                raise _Refused(f"Cannot assign to blocked name: {target.id}")
            self.scope[target.id] = value
        elif isinstance(target, (ast.Tuple, ast.List)):
            if not isinstance(value, (tuple, list)):
                raise ValueError("Cannot unpack non-sequence")
            if len(target.elts) != len(value):
                raise ValueError(
                    f"Unpack mismatch: {len(target.elts)} targets, {len(value)} values"
                )
            for t, v in zip(target.elts, value, strict=True):
                self._assign(t, v)
        elif isinstance(target, ast.Subscript):
            obj = self._eval_expr(target.value)
            idx = self._eval_expr(target.slice)
            obj[idx] = value
        else:
            raise _Refused(f"Unsupported assignment target: {type(target).__name__}")

    # --- expressions ------------------------------------------------------

    def _constant(self, node: ast.Constant) -> Any:
        return node.value

    def _name(self, node: ast.Name) -> Any:
        if node.id in self.scope:
            return self.scope[node.id]
        if node.id in _SAFE_FUNCTIONS:
            return _SAFE_FUNCTIONS[node.id]
        if node.id in _BLOCKED_FUNCTIONS:
            raise _Refused(f"Blocked function: {node.id}")
        raise ValueError(f"Unknown name: {node.id}")

    def _list(self, node: ast.List) -> list[Any]:
        result = [self._eval_expr(e) for e in node.elts]
        if len(result) > _MAX_COLLECTION:
            raise _Refused(f"Collection too large: {len(result)}")
        return result

    def _tuple(self, node: ast.Tuple) -> tuple[Any, ...]:
        return tuple(self._eval_expr(e) for e in node.elts)

    def _set(self, node: ast.Set) -> set[Any]:
        return {self._eval_expr(e) for e in node.elts}

    def _dict(self, node: ast.Dict) -> dict[Any, Any]:
        if any(key is None for key in node.keys):
            raise _Refused("Dict unpacking (**) is not supported")
        return {
            self._eval_expr(key): self._eval_expr(value)
            for key, value in zip(node.keys, node.values, strict=True)
            if key is not None
        }

    def _binary_operation(self, node: ast.BinOp) -> Any:
        return _binary(node.op, self._eval_expr(node.left), self._eval_expr(node.right))

    def _unary_operation(self, node: ast.UnaryOp) -> Any:
        op_fn = _UNARY_OPS.get(type(node.op))
        if op_fn is None:
            raise _Refused(f"Unsupported unary op: {type(node.op).__name__}")
        return op_fn(self._eval_expr(node.operand))

    def _boolean_operation(self, node: ast.BoolOp) -> Any:
        """``and`` stops at the first false value, ``or`` at the first true one."""
        stop_when = not isinstance(node.op, ast.And)
        result: Any = None
        for value in node.values:
            result = self._eval_expr(value)
            if bool(result) is stop_when:
                return result
        return result

    def _compare(self, node: ast.Compare) -> bool:
        left = self._eval_expr(node.left)
        for op, comparator in zip(node.ops, node.comparators, strict=True):
            op_fn = _COMPARE_OPS.get(type(op))
            if op_fn is None:
                raise _Refused(f"Unsupported comparison: {type(op).__name__}")
            right = self._eval_expr(comparator)
            if not op_fn(left, right):
                return False
            left = right
        return True

    def _if_expression(self, node: ast.IfExp) -> Any:
        return self._eval_expr(node.body if self._eval_expr(node.test) else node.orelse)

    def _subscript(self, node: ast.Subscript) -> Any:
        obj = self._eval_expr(node.value)
        part = node.slice
        if not isinstance(part, ast.Slice):
            return obj[self._eval_expr(part)]
        bounds = (part.lower, part.upper, part.step)
        lower, upper, step = (self._eval_expr(b) if b is not None else None for b in bounds)
        return obj[lower:upper:step]

    def _attribute(self, node: ast.Attribute) -> Any:
        if node.attr in _BLOCKED_ATTRS or node.attr.startswith("__"):
            raise _Refused(f"Blocked attribute: {node.attr}")
        owner = self._eval_expr(node.value)
        method = _method(owner, node.attr)
        if method is None:
            raise _Refused(f"Attribute not allowed: {type(owner).__name__}.{node.attr}")
        return method

    def _call(self, node: ast.Call) -> Any:
        func = self._eval_expr(node.func)
        if not self._vetted(func):
            raise _Refused(f"Function not allowed: {ast.dump(node.func)}")
        if any(keyword.arg is None for keyword in node.keywords):
            raise _Refused("Keyword unpacking (**) is not supported")
        args = [self._eval_expr(a) for a in node.args]
        kwargs = {kw.arg: self._eval_expr(kw.value) for kw in node.keywords if kw.arg}
        return func(*args, **kwargs)

    def _vetted(self, func: object) -> bool:
        """Whether ``func`` is one the evaluator hands out: a safe function, ``print``, a re or
        math function, or a safe method bound to a builtin value."""
        known = (
            self._print_function,
            *_SAFE_FUNCTIONS.values(),
            *_RE_FUNCTIONS.values(),
            *_MATH.values(),
        )
        if any(func is callable_ for callable_ in known):
            return True
        return (
            isinstance(func, types.BuiltinMethodType | types.MethodType)
            and _method(func.__self__, func.__name__) is not None
        )

    def _list_comprehension(self, node: ast.ListComp) -> list[Any]:
        return self._comprehend(node.generators, lambda: self._eval_expr(node.elt))

    def _set_comprehension(self, node: ast.SetComp) -> set[Any]:
        return set(self._comprehend(node.generators, lambda: self._eval_expr(node.elt)))

    def _dict_comprehension(self, node: ast.DictComp) -> dict[Any, Any]:
        def item() -> tuple[Any, Any]:
            return self._eval_expr(node.key), self._eval_expr(node.value)

        return dict(self._comprehend(node.generators, item))

    def _generator(self, node: ast.GeneratorExp) -> list[Any]:
        return self._comprehend(node.generators, lambda: self._eval_expr(node.elt))

    def _comprehend(
        self, generators: list[ast.comprehension], produce: Callable[[], Any]
    ) -> list[Any]:
        """What a comprehension produces, as a list; its loop names do not outlive it."""
        results: list[Any] = []
        self._generate(generators, 0, produce, results)
        if len(results) > _MAX_COLLECTION:
            raise _Refused(f"Comprehension produced too many items: {len(results)}")
        return results

    def _generate(
        self,
        generators: list[ast.comprehension],
        index: int,
        produce: Callable[[], Any],
        results: list[Any],
    ) -> None:
        if index == len(generators):
            results.append(produce())
            return
        generator = generators[index]
        saved: dict[str, Any] = {}
        for item in self._eval_expr(generator.iter):
            self._assign_comp(generator.target, item, saved)
            if all(self._eval_expr(condition) for condition in generator.ifs):
                self._generate(generators, index + 1, produce, results)
        for name, value in saved.items():
            if value is _SENTINEL:
                self.scope.pop(name, None)
            else:
                self.scope[name] = value

    def _assign_comp(self, target: ast.AST, value: Any, saved: dict[str, Any]) -> None:
        """Assign in comprehension scope, tracking previous values for restore."""
        if isinstance(target, ast.Name):
            if target.id not in saved:
                saved[target.id] = self.scope.get(target.id, _SENTINEL)
            self.scope[target.id] = value
        elif isinstance(target, ast.Tuple):
            if isinstance(value, (tuple, list)) and len(value) == len(target.elts):
                for t, v in zip(target.elts, value, strict=True):
                    self._assign_comp(t, v, saved)
        else:
            raise _Refused(f"Unsupported comp target: {type(target).__name__}")


def _binary(op: ast.operator, left: Any, right: Any) -> Any:
    """``left op right`` for a whitelisted operator; ``**`` keeps its exponent guard."""
    op_fn = _BINARY_OPS.get(type(op))
    if op_fn is None:
        raise _Refused(f"Unsupported binary op: {type(op).__name__}")
    if isinstance(op, ast.Pow) and isinstance(right, (int, float)) and abs(right) > _MAX_POWER:
        raise _Refused(f"Exponent too large: {right}")
    _check_growth(op, left, right)
    return op_fn(left, right)


_SEQUENCES = (str, bytes, list, tuple)


def _check_growth(op: ast.operator, left: Any, right: Any) -> None:
    """Refuse an operation whose result is too large, before it is made."""
    if isinstance(left, int) and isinstance(right, int):
        match op:
            case ast.Mult():
                _refuse_bits(left.bit_length() + right.bit_length())
            case ast.LShift():
                _refuse_bits(left.bit_length() + right)
            case ast.Pow() if right > 0:
                _refuse_bits(left.bit_length() * right)
        return
    if isinstance(op, ast.Mult):
        for sequence, times in ((left, right), (right, left)):
            if isinstance(sequence, _SEQUENCES) and isinstance(times, int):
                _refuse_length(len(sequence) * times, sequence)
    if isinstance(op, ast.Add) and isinstance(left, _SEQUENCES) and isinstance(right, type(left)):
        _refuse_length(len(left) + len(right), left)


# The nodes the evaluator runs: anything else is refused (see the module docstring).
_EXPRESSIONS: dict[type[ast.AST], Callable[[_SafeEvaluator, Any], Any]] = {
    ast.Constant: _SafeEvaluator._constant,
    ast.Name: _SafeEvaluator._name,
    ast.List: _SafeEvaluator._list,
    ast.Tuple: _SafeEvaluator._tuple,
    ast.Set: _SafeEvaluator._set,
    ast.Dict: _SafeEvaluator._dict,
    ast.BinOp: _SafeEvaluator._binary_operation,
    ast.UnaryOp: _SafeEvaluator._unary_operation,
    ast.BoolOp: _SafeEvaluator._boolean_operation,
    ast.Compare: _SafeEvaluator._compare,
    ast.IfExp: _SafeEvaluator._if_expression,
    ast.Subscript: _SafeEvaluator._subscript,
    ast.Attribute: _SafeEvaluator._attribute,
    ast.Call: _SafeEvaluator._call,
    ast.ListComp: _SafeEvaluator._list_comprehension,
    ast.SetComp: _SafeEvaluator._set_comprehension,
    ast.DictComp: _SafeEvaluator._dict_comprehension,
    ast.GeneratorExp: _SafeEvaluator._generator,
}
_STATEMENTS: dict[type[ast.AST], Callable[[_SafeEvaluator, Any], None]] = {
    ast.Expr: _SafeEvaluator._expression_statement,
    ast.Assign: _SafeEvaluator._assign_statement,
    ast.AugAssign: _SafeEvaluator._augmented_assignment,
    ast.For: _SafeEvaluator._for,
    ast.If: _SafeEvaluator._if,
    ast.Pass: _SafeEvaluator._pass,
    ast.Delete: _SafeEvaluator._delete,
}
_REFUSALS: dict[type[ast.AST], str] = {ast.JoinedStr: "f-strings are not supported"}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


@tool(
    capability="python",
    risk_level="high",
    requires_approval=True,
    approval_reason="Python execution can perform high-impact computation or resource use.",
)
def python_repl(code: str) -> str:
    """Execute Python code and return the result. Works like a Jupyter cell:
    the last expression's value is returned automatically, and print() output
    is captured and included.

    Use a bare expression on the last line to get its value — no print needed:
        python_repl("x = 2 + 2\\nx")           → "4"
        python_repl("sorted(['c','a','b'])")   → "['a', 'b', 'c']"
        python_repl("x = [1,2,3]\\nsum(x)")    → "6"

    print() also works (output is captured, not lost):
        python_repl("for x in [1,2,3]: print(x)")  → "1\\n2\\n3"

    Supports: variables, for loops, if/else, comprehensions, string/list/dict/set
    methods, and the re and math modules, which are there without an import. No imports,
    no file access, no while loops.

    An error of the program (``1/0``, a syntax error, an unknown name) is its output:
    ``"Error: ..."``, after what it printed. An output over 20,000 characters shows its start and
    its size: print less (a slice, a filter) to see another part.

    Args:
        code: Python code to execute. Last expression value is the result.

    Raises:
        ToolFailure: validation_error when the program uses what the sandbox does not run (an
            import, a while loop, a blocked function or attribute) or exceeds its size limits;
            ``details["output"]`` holds what it printed before.
    """
    evaluator = _SafeEvaluator()
    evaluator.scope |= {"re": re, "math": math}
    try:
        try:
            tree = ast.parse(code, mode="eval")
            evaluator.eval_node(tree)
        except SyntaxError:
            tree = ast.parse(code, mode="exec")
            evaluator.eval_node(tree)
        return evaluator.get_result()
    except _Refused as refused:
        captured = evaluator.shown_output()
        raise ToolFailure(
            "validation_error",
            f"{refused}; {_SUBSET}.",
            details={"output": captured} if captured else None,
        ) from refused
    except (
        ValueError,
        TypeError,
        SyntaxError,
        ArithmeticError,
        LookupError,
        AttributeError,
        RuntimeError,
        MemoryError,
        re.PatternError,
    ) as e:
        return evaluator.get_result(error=_said(e))
