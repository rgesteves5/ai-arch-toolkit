"""Tests for _convert.py: a tool receives its arguments in the types it is annotated with."""

from __future__ import annotations

import enum
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, time
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal, NotRequired, TypedDict
from uuid import UUID

import pytest
from pydantic import BaseModel, Field, field_validator

from ai_arch_toolkit.core import (
    ApprovalDecision,
    ApprovalRequest,
    ToolCall,
    ToolGroup,
    ToolResult,
    tool,
)


class Address(BaseModel):
    city: str = Field(min_length=2)
    since: date | None = None


class Color(enum.Enum):
    RED = "red"
    BLUE = "blue"


class Level(enum.IntEnum):
    LOW = 1
    HIGH = 2


class Corner(enum.Enum):
    """Values JSON has no form for: the model chooses by name."""

    TOP = (0, 1)
    BOTTOM = (0, 0)


@dataclass
class Point:
    x: int
    colors: list[Color] = field(default_factory=list)
    size: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        if self.x < 0:
            raise ValueError("x is negative")


class Window(TypedDict):
    start: date
    label: NotRequired[str]


async def _received(hint: Any, value: Any) -> tuple[ToolResult, Any]:
    """What a tool with one parameter of type ``hint`` receives for ``value``."""
    received: list[Any] = []

    def take(value: Any) -> str:
        received.append(value)
        return "ok"

    take.__annotations__["value"] = hint
    call = ToolCall(id="c", name="take", input={"value": value})
    result = await ToolGroup(tool(take)).async_execute(call)
    return result, received[0] if received else None


@pytest.mark.parametrize(
    ("hint", "value", "received"),
    [
        (Address, {"city": "Faro"}, Address(city="Faro")),
        (Address | None, {"city": "Faro"}, Address(city="Faro")),
        (Address | None, None, None),
        (list[Address], [{"city": "Faro"}], [Address(city="Faro")]),
        (dict[str, Address], {"home": {"city": "Faro"}}, {"home": Address(city="Faro")}),
        (Point, {"x": "3", "colors": ["red"]}, Point(3, [Color.RED])),
        (Color, "blue", Color.BLUE),
        (Level, 2, Level.HIGH),
        (Corner, "TOP", Corner.TOP),
        (Window, {"start": "2026-01-31"}, {"start": date(2026, 1, 31)}),
        (date, "2026-01-31", date(2026, 1, 31)),
        (datetime, "2026-01-31T09:30:00", datetime(2026, 1, 31, 9, 30)),
        (time, "09:30", time(9, 30)),
        (Decimal, "1.10", Decimal("1.10")),
        (Decimal, 0.1, Decimal("0.1")),
        (Path, "a/b", Path("a/b")),
        (UUID, "12345678123456781234567812345678", UUID(int=0x12345678123456781234567812345678)),
        (Sequence[str], ["a", "b"], ["a", "b"]),
        (Iterable[int], ["1"], [1]),
        (set[str], ["a", "a"], {"a"}),
        (frozenset[int], [1], frozenset({1})),
        (tuple[int, ...], [1, 2], (1, 2)),
        (tuple[str, int], ["a", "1"], ("a", 1)),
        (Mapping[str, int], {"a": "1"}, {"a": 1}),
        (dict[int, str], {"1": "a"}, {1: "a"}),
        (list[int], ["1", 2.0], [1, 2]),
        (list[int], "[1, 2]", [1, 2]),
        (list, [1, "a"], [1, "a"]),
        (dict, '{"a": 1}', {"a": 1}),
        (list[Any], [{"a": 1}, None], [{"a": 1}, None]),
        (list[int | str], ["1", 1], ["1", 1]),
        (list[int | None], [1, None], [1, None]),
        (date | str, "2026-01-31", date(2026, 1, 31)),
        (date | str, "tomorrow", "tomorrow"),
        (str | date, "2026-01-31", "2026-01-31"),
        (Literal["a", None], None, None),
        (Literal[0.5, 1.5], "0.5", 0.5),
        (Any, {"a": 1}, {"a": 1}),
    ],
)
async def test_an_argument_arrives_in_its_annotated_type(
    hint: Any, value: Any, received: Any
) -> None:
    result, got = await _received(hint, value)
    assert result.ok, result.to_model_text()
    assert got == received
    assert type(got) is type(received)


@pytest.mark.parametrize(
    ("hint", "value", "says"),
    [
        (Address, {"since": "2026-01-01"}, "argument 'value': city: Field required"),
        (Address, "Faro", "expected object, got str 'Faro'"),
        (list[Address], [{"city": "Faro"}, {"city": "F"}], "1: city: String should have"),
        (Point, {"x": -1}, "x is negative"),
        (Point, {}, "missing 1 required"),
        (Point, {"x": 1, "colors": ["green"]}, "colors: 0: expected one of ['red', 'blue']"),
        (Window, {"label": "a"}, "missing field(s) start"),
        (date, "tomorrow", "expected an ISO 8601 date, such as 2026-01-31, got 'tomorrow'"),
        (Decimal, "NaN", "expected a number"),
        (list[int], ["wrong"], "0: expected int, got 'wrong'"),
        (list[str], "a,b", "expected array, got str 'a,b'"),
        (dict[str, int], [1], "expected object, got list"),
        (tuple[str, int], ["a"], "expected 2 items, got 1"),
        (list[int | None], ["x"], "0: expected int"),
        (list[Literal["a"]], ["b"], "expected one of ['a']"),
    ],
)
async def test_one_that_does_not_fit_is_refused(hint: Any, value: Any, says: str) -> None:
    result, got = await _received(hint, value)
    assert result.error is not None
    assert result.error.type == "validation_error"
    assert says in result.error.message
    assert got is None


async def test_a_person_approves_the_json_and_never_a_call_that_cannot_run() -> None:
    asked: list[ApprovalRequest] = []

    def approve(request: ApprovalRequest) -> ApprovalDecision:
        asked.append(request)
        return ApprovalDecision.approve()

    received: list[Address] = []

    @tool(requires_approval=True)
    def ship(to: Address) -> str:
        """Ship."""
        received.append(to)
        return "shipped"

    group = ToolGroup(ship, approval_handler=approve)
    refused = await group.async_execute(ToolCall(id="1", name="ship", input={"to": {}}))
    assert refused.error is not None
    assert asked == []

    result = group.execute(ToolCall(id="2", name="ship", input={"to": {"city": "Faro"}}))
    assert result.ok
    assert asked[0].arguments == {"to": {"city": "Faro"}}
    assert received == [Address(city="Faro")]


def test_hints_that_do_not_resolve_leave_the_json() -> None:
    def take(value: Missing) -> str:  # type: ignore[name-defined] # noqa: F821
        return repr(value)

    result = ToolGroup(take).execute(ToolCall(id="1", name="take", input={"value": {"a": 1}}))
    assert result.value == "{'a': 1}"


@dataclass
class Asserts:
    x: int

    def __post_init__(self) -> None:
        if self.x == 1:
            raise RuntimeError("x must not be 1")
        if self.x == 0:
            raise AssertionError  # as an assert without a message, under python alone


class Validates(BaseModel):
    x: int

    @field_validator("x")
    @classmethod
    def _known(cls, value: int) -> int:
        return {1: 1}[value]


@pytest.mark.parametrize(
    ("hint", "value", "said"),
    [
        (Asserts, {"x": 1}, "x must not be 1"),
        (Asserts, {"x": 0}, "AssertionError"),
        (Validates, {"x": 2}, "2"),
        (list[int], "[" * 200_000, "expected"),
        (dict, "[" * 200_000, "expected"),
    ],
)
async def test_whatever_a_type_raises_is_a_refusal(hint: Any, value: Any, said: str) -> None:
    """It left the executor, and took with it the results of the calls before."""
    result, _ = await _received(hint, value)
    assert result.error is not None and result.error.type == "validation_error"
    assert said in result.to_model_text()


async def test_a_type_whose_hints_do_not_resolve_gets_the_json() -> None:
    @dataclass
    class Checked:
        day: OnlyForTheChecker  # type: ignore[name-defined]  # noqa: F821

    result, received = await _received(Checked, {"day": "2026-01-31"})
    assert result.ok and received == {"day": "2026-01-31"}


class Limits(BaseModel):
    limit: int = 10


class Search(BaseModel):
    query: str
    limit: int = 10


@pytest.mark.parametrize(
    ("hint", "value", "received"),
    [
        (dict[str, Any] | str, '{"b": 1.0,  "a": [1]}', '{"b": 1.0,  "a": [1]}'),
        (list[str] | str, '["a"]', '["a"]'),
        (dict[str, Any] | str, {"a": 1}, {"a": 1}),
        (Limits | Search, {"query": "cats"}, Search(query="cats")),
        (Limits | Search, {"limit": 3}, Limits(limit=3)),
        (list[Limits | Search], [{"query": "cats"}], [Search(query="cats")]),
        (list[Limits] | list[Search], [{"query": "cats"}], [Search(query="cats")]),
        (Limits | dict[str, Any], {"query": "cats"}, {"query": "cats"}),
        (list[int] | list[str], ["1", "2"], ["1", "2"]),
        (list[int] | list[str], [1, 2], [1, 2]),
    ],
)
async def test_a_union_takes_the_member_that_keeps_what_was_sent(
    hint: Any, value: Any, received: Any
) -> None:
    """The first model that validated won, and dropped the fields it did not declare."""
    result, got = await _received(hint, value)
    assert result.ok, result.to_model_text()
    assert got == received and type(got) is type(received)


def test_annotations_set_by_hand_reach_the_tool() -> None:
    """From Python 3.14 on, ``functools.wraps`` leaves them out: the tool got the raw JSON."""

    def take(value, other):
        return f"{value!r} {other!r}"

    take.__annotations__ = {"value": date, "other": int | None}
    group = ToolGroup(tool(take))
    given = {"value": "2026-01-31", "other": None}
    result = group.execute(ToolCall(id="1", name="take", input=given))
    assert result.value == "datetime.date(2026, 1, 31) None"
    refused = group.execute(ToolCall(id="2", name="take", input={"value": None, "other": 1}))
    assert refused.error is not None and refused.error.type == "validation_error"


class TestWhatTheModelIsTold:
    @staticmethod
    def _announced(hint: Any) -> Any:
        def take(value: Any) -> str:
            return ""

        take.__annotations__["value"] = hint
        return ToolGroup(tool(take)).definitions[0]["input_schema"]["properties"]["value"]

    @pytest.mark.parametrize(
        ("hint", "schema"),
        [
            (Sequence[str], {"type": "array", "items": {"type": "string"}}),
            (set[int], {"type": "array", "items": {"type": "integer"}}),
            (Sequence, {"type": "array"}),
            (Mapping[str, int], {"type": "object"}),
            (Literal[0.5, 1.5], {"type": "number", "enum": [0.5, 1.5]}),
            (Literal[1, 1.5], {"type": "number", "enum": [1, 1.5]}),
            (
                Literal["a", 1],
                {
                    "anyOf": [
                        {"type": "string", "enum": ["a"]},
                        {"type": "integer", "enum": [1]},
                    ]
                },
            ),
            (Literal["a", None], {"type": "string", "enum": ["a"]}),
            (Corner, {"type": "string", "enum": ["TOP", "BOTTOM"]}),
        ],
    )
    def test_the_schema_says_what_the_tool_takes(self, hint: Any, schema: Any) -> None:
        assert self._announced(hint) == schema

    def test_a_key_marked_not_required_is_not(self) -> None:
        """Its mark is text under ``from __future__ import annotations``, and was missed."""
        assert self._announced(Window)["required"] == ["start"]

    def test_a_field_the_class_fills_in_is_not_asked_for(self) -> None:
        assert list(self._announced(Point)["properties"]) == ["x", "colors"]
