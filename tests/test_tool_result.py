"""Tests for _result.py: what the model reads of whatever a tool returns."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from pathlib import PurePosixPath
from typing import Any

import pytest
from pydantic import BaseModel

from ai_arch_toolkit.core import ToolCall, ToolGroup, tool
from ai_arch_toolkit.core._content import image


class Person(BaseModel):
    name: str
    born: date


@dataclass
class Point:
    x: int


CYCLE: list[Any] = []
CYCLE.append(CYCLE)


@pytest.mark.parametrize(
    ("value", "text"),
    [
        ("as it is", "as it is"),
        (None, "null"),
        ({"cidade": "Évora"}, '{"cidade": "Évora"}'),
        (date(2026, 1, 2), '"2026-01-02"'),
        ({"price": Decimal("1.10"), "at": PurePosixPath("/a")}, '{"price": "1.10", "at": "/a"}'),
        ({3}, "[3]"),
        (Person(name="Ana", born=date(2000, 1, 2)), '{"name": "Ana", "born": "2000-01-02"}'),
        ([Point(1)], '[{"x": 1}]'),
        (b"\x00\x01", '"<2 bytes>"'),
        (image(b"\x89PNG"), '{"source": "<4 bytes>", "media_type": "image/png"}'),
        ({(1, 2): 3}, "{(1, 2): 3}"),
        (CYCLE, "[[...]]"),
    ],
)
async def test_a_tool_may_return_any_value(value: Any, text: str) -> None:
    """RC32: a date raised ``TypeError`` out of the executor, after the tool had run."""

    @tool
    def answer() -> Any:
        """Answer."""
        return value

    result = await ToolGroup(answer).async_execute(ToolCall(id="c", name="answer", input={}))
    assert result.ok
    assert result.to_model_text() == text
