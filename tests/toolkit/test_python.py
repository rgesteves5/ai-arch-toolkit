"""python_repl's output: a program's output cannot be read again, so a long one shows its start,
its size and how to print less (T09)."""

from __future__ import annotations

import time

import pytest

from ai_arch_toolkit.core._tools._result import ToolFailure
from ai_arch_toolkit.toolkit.tools import _python
from ai_arch_toolkit.toolkit.tools._python import python_repl

_PRINTED = sum(len(f"{n}\n") for n in range(6000))


def test_a_long_output_shows_its_start_its_size_and_how_to_print_less() -> None:
    result = python_repl("for n in range(6000):\n    print(n)")

    shown, footer = result.rsplit("\n[", 1)
    numbers = shown.splitlines()
    assert numbers == [str(n) for n in range(len(numbers))]
    assert len(shown) <= _python._MAX_OUTPUT
    assert footer.startswith(f"chars 0-{len(shown) + 1} of {_PRINTED} | the rest is not kept")
    assert "printing less" in footer


def test_the_last_value_and_an_error_come_after_a_long_output() -> None:
    value = python_repl("for n in range(6000):\n    print(n)\n'the answer'")
    error = python_repl("for n in range(6000):\n    print(n)\n1/0")

    assert value.endswith("]\n\nthe answer")
    assert error.endswith("]\n\nError: division by zero")


def test_what_a_program_prints_is_kept_only_up_to_the_limit() -> None:
    evaluator = _python._SafeEvaluator()

    for _ in range(50):
        evaluator.scope["print"]("y" * 10_000)

    assert evaluator.printed.total == 50 * 10_001
    assert len(evaluator.printed.text) == _python._MAX_OUTPUT + 1


def test_a_short_output_is_unchanged() -> None:
    assert python_repl('print("a")\nprint("b")\n2+2') == "a\nb\n\n4"


def test_a_refusal_keeps_what_was_printed_within_the_limit() -> None:
    with pytest.raises(ToolFailure) as caught:
        python_repl("for n in range(6000):\n    print(n)\nimport os")

    output = caught.value.error.details["output"]
    assert output.startswith("0\n1\n2\n") and "| the rest is not kept" in output


@pytest.mark.parametrize(
    ("code", "shown"),
    [
        ('"a".strip("a")', ""),  # an empty string is a value, not None
        ('print("x")\n""', "x\n\n"),
        ("None", "None"),
        ("x = 1", "None"),
        ('print("x")', "x"),
    ],
)
def test_a_value_shows_when_there_is_one_even_empty(code: str, shown: str) -> None:
    assert python_repl(code) == shown


@pytest.mark.parametrize(
    ("code", "shown"),
    [
        ("math.gcd(4, 6)", "2"),
        ("round(math.pi, 2)", "3.14"),
        ("math.factorial(5) + factorial(5)", "240"),
        ("math.prod([2, 3, 4])", "24"),
        ("type(range(3)) == range", "True"),
        ("isinstance(range(3), range), isinstance(1, (str, int))", "(True, True)"),
        ("list(map(range, [2, 3]))", "[range(0, 2), range(0, 3)]"),
        ("list(range(10, 0, -3))", "[10, 7, 4, 1]"),
        ("sum([[1], [2, 3]], [])", "[1, 2, 3]"),
        ("'a'.join(['x', 'y']) + 'z'.center(3, '*')", "xay*z*"),
        ("list(map('-'.join, [['a', 'b']]))", "['a-b']"),
        ("'aXbX'.replace('X', '--', 1)", "a--bX"),
        ("[0] * 3 + [1]", "[0, 0, 0, 1]"),
        ("x = [1]\nx.extend((2, 3))\nx", "[1, 2, 3]"),
    ],
)
def test_the_guarded_functions_work_as_python_s_own(code: str, shown: str) -> None:
    assert python_repl(code) == shown


@pytest.mark.parametrize(
    ("code", "said"),
    [
        ("re.search('(', 'x')", "missing )"),
        ("'x'.encode('nope')", "unknown encoding"),
        ("{'a': 1}['b']", "no key 'b'"),
        ("math.nope(1)", None),
        ("'a'.join([1])", "expected str"),
    ],
)
def test_an_error_of_the_program_is_its_output(code: str, said: str | None) -> None:
    if said is None:
        with pytest.raises(ToolFailure, match="Attribute not allowed"):
            python_repl(code)
    else:
        assert said in python_repl(code)


@pytest.mark.parametrize(
    "code",
    [
        "list(map(range, [10**12]))",
        "sorted([10**12], key=range)",
        "list(map(type(range(1)), [10**12]))",
        "range(10**30)",
        "[0] * 10**9",
        "'x' * 10**9",
        "10**9 * (1, 2)",
        "1 << 10**10",
        "factorial(10**6)",
        "list(map(math.factorial, [10**6]))",
        "comb(10**6, 5 * 10**5)",
        "perm(10**6)",
        "math.prod([10**1000] * 10**4)",
        "x = 3\nfor _ in range(40): x = x * x",
        "x = [1]\nfor _ in range(40): x += x",
        "x = [1]\nfor _ in range(40): x.extend(x)",
        "x = 'ab'\nfor _ in range(40): x = x.replace('a', 'aa')",
        "list(map('x'.ljust, [10**10]))",
        "('x' * 10**6).join(['a'] * 10**4)",
        "x = [0] * 10**4\nx = [x] * 10**4\nprint(x)",
        "[[0] * 10**4] * 10**4",
    ],
)
def test_a_result_of_any_size_is_refused_before_it_is_made(code: str) -> None:
    started = time.monotonic()

    with pytest.raises(ToolFailure, match=r"(?i)too (large|much)") as caught:
        python_repl(code)

    assert caught.value.error.type == "validation_error"
    assert time.monotonic() - started < 2
