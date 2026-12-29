"""Tests for reflexion_flow factory."""

from __future__ import annotations

from typing import Any, cast
from unittest.mock import AsyncMock

import pytest

from ai_arch_toolkit.core._response import Response, Usage
from ai_arch_toolkit.core._state import State
from ai_arch_toolkit.core._tools._group import ToolGroup
from ai_arch_toolkit.toolkit.agents.flows._reflexion import (
    reflexion_flow,
    reflexion_initial_state,
)


def _make_response(text: str = "", cost: float = 0.001) -> Response:
    return Response(
        text=text,
        usage=Usage(input_tokens=10, output_tokens=5),
        cost=cost,
    )


class TestReflexionFlow:
    async def test_passes_on_first_attempt(self) -> None:
        llm = AsyncMock()
        llm.complete = AsyncMock(return_value=_make_response(text="good answer"))
        tools = ToolGroup()

        def evaluator(task: str, answer: str) -> float:
            return 0.9  # Above threshold

        flow = reflexion_flow(llm, tools, evaluator=evaluator, threshold=0.7)
        state = State(operational=reflexion_initial_state("task"))
        await flow.run(state)

        assert state.get("score") == 0.9
        assert state.get("passed") is True

    async def test_reflects_and_retries(self) -> None:
        call_count = 0

        async def mock_complete(messages, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count <= 2:
                # First attempt + first reflection
                return _make_response(text=f"attempt {call_count}")
            return _make_response(text="better answer")

        llm = AsyncMock()
        llm.complete = AsyncMock(side_effect=mock_complete)
        tools = ToolGroup()

        scores = iter([0.3, 0.9])

        def evaluator(task: str, answer: str) -> float:
            return next(scores)

        flow = reflexion_flow(llm, tools, evaluator=evaluator, threshold=0.7, max_retries=3)
        state = State(operational=reflexion_initial_state("task"))
        await flow.run(state)

        # Should have reflections
        reflections = state.get("reflections", [])
        assert len(reflections) >= 1

    async def test_max_retries_exhausted(self) -> None:
        llm = AsyncMock()
        llm.complete = AsyncMock(return_value=_make_response(text="bad answer"))
        tools = ToolGroup()

        def evaluator(task: str, answer: str) -> float:
            return 0.1  # Always below threshold

        flow = reflexion_flow(llm, tools, evaluator=evaluator, threshold=0.7, max_retries=2)
        state = State(operational=reflexion_initial_state("task"))
        await flow.run(state)

        # Should have exhausted retries
        assert state.get("passed") is False


class TestReflexionInitialState:
    def test_creates_initial_state(self) -> None:
        init = reflexion_initial_state("my task")
        assert init["task"] == "my task"
        assert init["reflections"] == []
        assert init["passed"] is False


async def test_no_reflection_is_paid_for_after_the_last_attempt() -> None:
    llm = AsyncMock()
    llm.complete = AsyncMock(return_value=_make_response(text="bad answer"))
    flow = reflexion_flow(llm, ToolGroup(), evaluator=lambda _t, _a: 0.1, max_retries=2)
    state = State(operational=reflexion_initial_state("task"))

    await flow.run(state)

    assert llm.complete.await_count == 3  # attempt, reflect, attempt
    assert len(state["reflections"]) == 1


class _AsyncJudge:
    async def __call__(self, task: str, answer: str) -> float:
        return 0.9


async def _judge(task: str, answer: str) -> float:
    return 0.9


@pytest.mark.parametrize("evaluator", [_judge, _AsyncJudge()])
def test_an_async_evaluator_is_refused_before_anything_is_paid_for(evaluator: Any) -> None:
    with pytest.raises(ValueError, match="evaluator must be a plain function"):
        reflexion_flow(AsyncMock(), ToolGroup(), evaluator=evaluator)


async def test_an_evaluator_that_returns_a_coroutine_says_so() -> None:
    llm = AsyncMock()
    llm.complete = AsyncMock(return_value=_make_response(text="answer"))
    flow = reflexion_flow(llm, ToolGroup(), evaluator=cast(Any, lambda t, a: _judge(t, a)))

    result = await flow.run(State(operational=reflexion_initial_state("task")))

    assert "evaluator must return a number, got coroutine" in (
        result.results["evaluate"].error or ""
    )


def test_at_least_one_attempt_is_needed() -> None:
    with pytest.raises(ValueError, match="max_retries must be at least 1"):
        reflexion_flow(AsyncMock(), ToolGroup(), evaluator=lambda _t, _a: 1.0, max_retries=0)


async def test_a_second_run_on_the_same_state_reflects_too() -> None:
    llm = AsyncMock()
    llm.complete = AsyncMock(return_value=_make_response(text="bad answer"))
    flow = reflexion_flow(llm, ToolGroup(), evaluator=lambda _t, _a: 0.1, max_retries=2)
    state = State(operational={**reflexion_initial_state("task"), "attempts": 7})

    for calls in (3, 6):
        await flow.run(state)
        assert llm.complete.await_count == calls  # attempt, reflect, attempt
    assert state["attempts"] == 7  # another's key
