"""Turn a call's JSON arguments into the types the tool's parameters are annotated with.

The model sends JSON, and the validator leaves it as JSON: the gates, the approver and the audit
see what came. Here each value becomes what its annotation says, just before the tool runs: a
Pydantic model, a dataclass or an ``Enum`` member built from its JSON, a ``date`` from its ISO
text, a ``set`` or a ``tuple`` from a list, and the same inside lists, mappings and fields. A
value of the annotated type already, and one whose annotation says nothing here (``Any``, a class
of the app's), stays as it is.
"""

from __future__ import annotations

import dataclasses
import datetime
import decimal
import enum
import pathlib
import types
import typing
import uuid
from collections.abc import Callable, Mapping
from typing import Any, get_type_hints

from ai_arch_toolkit.core._tools._schema import (
    ARRAYS,
    OBJECTS,
    _bare,
    _described_function,
    _is_typeddict,
    enum_values,
    required_keys,
)
from ai_arch_toolkit.core._tools._validation import (
    ArgumentError,
    to_array,
    to_boolean,
    to_integer,
    to_number,
    to_object,
)


class _Unfit(Exception):
    """A value its annotation does not take: where in the argument, and why."""

    def __init__(self, why: str, *path: str) -> None:
        super().__init__(why)
        self.why = why
        self.path = path

    def inside(self, key: object) -> _Unfit:
        return _Unfit(self.why, str(key), *self.path)


def typed_arguments(fn: Callable[..., Any], arguments: Mapping[str, Any]) -> dict[str, Any]:
    """``arguments``, already valid for the tool's schema, as ``fn``'s annotations type them.

    Raises:
        ArgumentError: A value does not make what its annotation says (a missing field, a date
            that is none).
    """
    try:
        hints = get_type_hints(_described_function(fn))
    except Exception:  # hints that do not resolve: the tool gets the JSON
        return dict(arguments)
    typed = dict(arguments)
    for name, value in arguments.items():
        if name not in hints or value is None:
            continue
        try:
            typed[name] = _typed(value, hints[name])
        except _Unfit as unfit:
            where = "".join(f"{step}: " for step in unfit.path)
            raise ArgumentError(f"argument {name!r}: {where}{unfit.why}", name) from unfit
        except Exception as exc:  # the types are the app's: whatever they raise is a refusal
            raise ArgumentError(f"argument {name!r}: {_said(exc)}", name) from exc
    return typed


def _said(exc: Exception) -> str:
    return str(exc) or type(exc).__name__


def _typed(value: Any, hint: Any) -> Any:
    hint = _bare(hint)
    origin = typing.get_origin(hint)
    if origin in (types.UnionType, typing.Union):
        return _one_of(value, typing.get_args(hint))
    if origin is typing.Literal:
        if value not in typing.get_args(hint):
            raise _Unfit(f"expected one of {list(typing.get_args(hint))!r}, got {value!r}")
        return value
    kind = origin or hint
    if not isinstance(kind, type) or kind is object:
        return value
    for builds, build in _BUILDERS:
        if builds(kind):
            return build(value, kind, typing.get_args(hint))
    return value


def _one_of(value: Any, members: tuple[Any, ...]) -> Any:
    """``value`` as the first member that takes it: a plain JSON type only as it is, before any
    is converted, so ``int | str`` keeps ``"1"`` and ``str | date`` a date's text.

    A text stays one where the union takes texts, also when it reads as JSON (``dict | str``).
    A model that leaves out some of the fields sent gives way to a member that keeps more.
    """
    if value is None and type(None) in members:
        return None
    members = tuple(member for member in members if member is not type(None))
    if isinstance(value, str) and any(_bare(member) is str for member in members):
        members = tuple(member for member in members if not _reads_json(member))
    refusals: list[str] = []
    for exact in (True, False):
        partial: list[tuple[int, Any]] = []
        for member in members:
            if exact and not _is_plain(value, member):
                continue
            try:
                found = _typed(value, member)
            except _Unfit as unfit:
                refusals.append(unfit.why)
                continue
            lost = _lost(value, found)
            if not lost:
                return found
            partial.append((lost, found))
        if partial:
            return min(partial, key=lambda one: one[0])[1]
    raise _Unfit(refusals[0])


def _reads_json(hint: Any) -> bool:
    """Whether a text sent for ``hint`` is read as the JSON of a list or an object."""
    hint = _bare(hint)
    kind = typing.get_origin(hint) or hint
    if not isinstance(kind, type):
        return False
    return (
        kind in ARRAYS or kind in OBJECTS or _is_typeddict(kind) or dataclasses.is_dataclass(kind)
    )


def _is_plain(value: Any, hint: Any) -> bool:
    """Whether the plain JSON types in ``hint`` are the value's own, its items' included."""
    hint = _bare(hint)
    origin, args = typing.get_origin(hint), typing.get_args(hint)
    if origin in (types.UnionType, typing.Union):
        return any(_is_plain(value, member) for member in args)
    if hint in _SCALARS:
        return type(value) is hint
    if origin in ARRAYS and isinstance(value, list) and len(set(args) - {Ellipsis}) == 1:
        return all(_is_plain(item, args[0]) for item in value)
    if origin in OBJECTS and isinstance(value, dict) and len(args) == 2:
        return all(_is_plain(item, args[1]) for item in value.values())
    return True


def _lost(value: Any, found: Any) -> int:
    """How many of the fields sent the models in ``found`` left out: Pydantic ignores what a model
    does not declare."""
    if isinstance(value, list) and isinstance(found, list | tuple):
        return sum(_lost(*pair) for pair in zip(value, found, strict=False))
    taken = getattr(found, "model_fields_set", None)
    if taken is None or not isinstance(value, Mapping):
        return 0
    return max(0, len(value) - len(taken))


def _scalar(value: Any, kind: type, _args: tuple[Any, ...]) -> Any:
    ok, converted = _SCALARS[kind](value)
    if not ok:
        raise _Unfit(f"expected {kind.__name__}, got {value!r}")
    return converted


def _array(value: Any, kind: type, args: tuple[Any, ...]) -> Any:
    ok, items = to_array(value)
    if not ok:
        raise _Unfit(f"expected a list, got {value!r}")
    if not isinstance(items, list | tuple):
        return items  # not JSON: an object the app passed
    if kind is tuple and args and args[-1] is not Ellipsis:
        if len(items) != len(args):
            raise _Unfit(f"expected {len(args)} items, got {len(items)}")
        return tuple(_each(items, args))
    return ARRAYS[kind](_each(items, (args[0],) * len(items) if args else ()))


def _each(items: Any, hints: tuple[Any, ...]) -> list[Any]:
    if not hints:
        return list(items)
    return [
        _nested(item, hint, index)
        for index, (item, hint) in enumerate(zip(items, hints, strict=True))
    ]


def _nested(value: Any, hint: Any, key: object) -> Any:
    """A value inside another; ``None`` only where its annotation takes it."""
    try:
        return _typed(value, hint)
    except _Unfit as unfit:
        raise unfit.inside(key) from None


def _object(value: Any, _kind: type, args: tuple[Any, ...]) -> Any:
    ok, fields = to_object(value)
    if not ok:
        raise _Unfit(f"expected an object, got {value!r}")
    if not args or not isinstance(fields, Mapping):
        return fields
    return {_nested(k, args[0], k): _nested(v, args[1], k) for k, v in fields.items()}


def _fields(value: Any, hints: Mapping[str, Any]) -> dict[str, Any]:
    ok, fields = to_object(value)
    if not ok or not isinstance(fields, Mapping):
        raise _Unfit(f"expected an object, got {value!r}")
    return {k: _nested(v, hints[k], k) if k in hints else v for k, v in fields.items()}


def _class_hints(kind: type) -> dict[str, Any] | None:
    """A class's hints; ``None`` when they do not resolve (a type imported for the checker only),
    and the tool then gets the JSON."""
    try:
        return get_type_hints(kind)
    except Exception:
        return None


def _typed_dict(value: Any, kind: type, _args: tuple[Any, ...]) -> Any:
    if (hints := _class_hints(kind)) is None:
        return value
    fields = _fields(value, hints)
    if missing := sorted(required_keys(kind) - fields.keys()):
        raise _Unfit(f"missing field(s) {', '.join(missing)}")
    return fields


def _dataclass(value: Any, kind: type, _args: tuple[Any, ...]) -> Any:
    if isinstance(value, kind) or (hints := _class_hints(kind)) is None:
        return value
    fields = _fields(value, hints)
    try:
        return kind(**fields)
    except Exception as exc:  # its own checks: an assert, whatever __post_init__ raises
        raise _Unfit(_said(exc)) from exc


def _model(value: Any, kind: Any, _args: tuple[Any, ...]) -> Any:
    """A Pydantic model, known by its methods: the core does not import Pydantic."""
    try:
        return kind.model_validate(value)
    except Exception as exc:  # Pydantic's ValidationError, or whatever a validator raises
        errors = getattr(exc, "errors", None)
        if not callable(errors):
            raise _Unfit(_said(exc)) from exc
        found: Any = errors()
        said = [f"{'.'.join(str(step) for step in e['loc'])}: {e['msg']}" for e in found]
        raise _Unfit("; ".join(line.removeprefix(": ") for line in said)) from exc


def _member(value: Any, kind: Any, _args: tuple[Any, ...]) -> Any:
    if isinstance(value, kind):
        return value
    for member, announced in zip(kind, enum_values(kind), strict=True):
        if announced == value and isinstance(announced, bool) == isinstance(value, bool):
            return member
    raise _Unfit(f"expected one of {enum_values(kind)!r}, got {value!r}")


def _from_text(value: Any, kind: type, _args: tuple[Any, ...]) -> Any:
    if isinstance(value, kind):
        return value
    said, read = _TEXTS[kind]
    try:
        return read(value)
    except (TypeError, ValueError, ArithmeticError) as exc:
        raise _Unfit(f"expected {said}, got {value!r}") from exc


def _decimal(value: Any) -> decimal.Decimal:
    if isinstance(value, bool):
        raise ValueError("a boolean is no number")
    number = decimal.Decimal(str(value))
    if not number.is_finite():
        raise ValueError("not a finite number")
    return number


_SCALARS: dict[Any, Callable[[Any], tuple[bool, Any]]] = {
    str: lambda value: (True, value),  # any JSON value goes where a text is asked for (D7)
    bool: to_boolean,
    int: to_integer,
    float: to_number,
}

# What a text stands for, in the words of a refusal, and how it is read.
_TEXTS: dict[type, tuple[str, Callable[[Any], Any]]] = {
    datetime.datetime: (
        "an ISO 8601 date and time, such as 2026-01-31T09:30:00",
        datetime.datetime.fromisoformat,
    ),
    datetime.date: ("an ISO 8601 date, such as 2026-01-31", datetime.date.fromisoformat),
    datetime.time: ("an ISO 8601 time, such as 09:30", datetime.time.fromisoformat),
    decimal.Decimal: ("a number", _decimal),
    uuid.UUID: ("a UUID", uuid.UUID),
    pathlib.Path: ("a path", pathlib.Path),
    pathlib.PurePath: ("a path", pathlib.PurePath),
}

type _Builder = Callable[[Any, Any, tuple[Any, ...]], Any]

_BUILDERS: tuple[tuple[Callable[[Any], bool], _Builder], ...] = (
    (lambda kind: kind in _SCALARS, _scalar),
    (lambda kind: kind in ARRAYS, _array),
    (lambda kind: kind in OBJECTS, _object),
    (lambda kind: kind in _TEXTS, _from_text),
    (lambda kind: issubclass(kind, enum.Enum), _member),
    (_is_typeddict, _typed_dict),
    (dataclasses.is_dataclass, _dataclass),
    (lambda kind: hasattr(kind, "model_validate"), _model),
)
