"""Tests for llm_compiler_flow factory."""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock

import pytest

from ai_arch_toolkit.core._response import Response, Usage
from ai_arch_toolkit.core._state import State
from ai_arch_toolkit.core._tools._group import ToolGroup
from ai_arch_toolkit.toolkit.agents.flows._llm_compiler import (
    llm_compiler_flow,
    llm_compiler_initial_state,
)
from ai_arch_toolkit.toolkit.budget import BudgetPolicy
from tests.fake_provider import MODEL, USAGE, Reply, fake_llm


def _make_response(text: str = "", cost: float = 0.001) -> Response:
    return Response(
        text=text,
        usage=Usage(input_tokens=10, output_tokens=5),
        cost=cost,
    )


class TestLLMCompilerFlow:
    async def test_plan_execute_join(self) -> None:
        dag_plan = "$1. Research topic [deps: none]\n$2. Summarize findings [deps: $1]\n"

        llm = AsyncMock()
        llm.complete = AsyncMock(
            side_effect=[
                _make_response(text=dag_plan),  # plan
                _make_response(text="Research results"),  # execute task 1
                _make_response(text="Summary done"),  # execute task 2
                _make_response(text="Final synthesis"),  # join
            ]
        )
        tools = ToolGroup()

        flow = llm_compiler_flow(llm, tools, max_replans=0)
        state = State(operational=llm_compiler_initial_state("Research and summarize AI"))
        result = await flow.run(state)

        assert state.get("answer") is not None
        assert result.trace.flow_name == "llm_compiler"

    async def test_parallel_tasks(self) -> None:
        dag_plan = "$1. Task A [deps: none]\n$2. Task B [deps: none]\n$3. Combine [deps: $1, $2]\n"

        llm = AsyncMock()
        llm.complete = AsyncMock(
            side_effect=[
                _make_response(text=dag_plan),  # plan
                _make_response(text="Result A"),  # task 1
                _make_response(text="Result B"),  # task 2
                _make_response(text="Combined"),  # task 3
                _make_response(text="Final"),  # join
            ]
        )
        tools = ToolGroup()

        flow = llm_compiler_flow(llm, tools, max_replans=0)
        state = State(operational=llm_compiler_initial_state("parallel task"))
        await flow.run(state)

        assert state.get("answer") is not None

    async def test_a_reference_is_replaced_by_its_whole_task_number(self) -> None:
        plan = (
            "$1. Find alpha [deps: none]\n"
            "$10. Find beta [deps: none]\n"
            "$11. Combine $1 and $10 [deps: $1, $10]\n"
        )
        subtasks: list[str] = []

        async def complete(messages: list[dict[str, Any]], **kwargs: Any) -> Response:
            system = kwargs.get("system") or ""
            if system.startswith("Subtask: "):
                subtasks.append(system.removeprefix("Subtask: "))
                return _make_response(f"<{subtasks[-1]}>")  # a subtask's result
            if "planning agent" in system:
                return _make_response(plan)
            return _make_response("final")  # the joiner

        llm = AsyncMock()
        llm.complete = AsyncMock(side_effect=complete)

        flow = llm_compiler_flow(llm, ToolGroup(), max_replans=0)
        state = State(operational=llm_compiler_initial_state("task"))
        await flow.run(state)

        assert subtasks[-1] == "Combine <Find alpha> and <Find beta>"
        assert state.get("answer") == "final"

    async def test_replan(self) -> None:
        dag_plan = "$1. Do something [deps: none]"

        llm = AsyncMock()
        llm.complete = AsyncMock(
            side_effect=[
                _make_response(text=dag_plan),  # plan (attempt 1)
                _make_response(text="Partial"),  # execute
                _make_response(text="REPLAN: need more"),  # join → replan
                _make_response(text=dag_plan),  # plan (attempt 2)
                _make_response(text="Better"),  # execute
                _make_response(text="Final answer"),  # join → done
            ]
        )
        tools = ToolGroup()

        flow = llm_compiler_flow(llm, tools, max_replans=1)
        state = State(operational=llm_compiler_initial_state("task"))
        await flow.run(state)

        assert state.get("answer") is not None

    async def test_exec_llm_override(self) -> None:
        planner = AsyncMock()
        planner.complete = AsyncMock(return_value=_make_response("$1. Do it [deps: none]"))
        executor = AsyncMock()
        executor.complete = AsyncMock(return_value=_make_response("done"))
        joiner = AsyncMock()
        joiner.complete = AsyncMock(return_value=_make_response("final"))
        default = AsyncMock()
        default.complete = AsyncMock(return_value=_make_response("unused"))

        flow = llm_compiler_flow(
            default,
            ToolGroup(),
            max_replans=0,
            planner_llm=planner,
            exec_llm=executor,
            joiner_llm=joiner,
        )
        state = State(operational=llm_compiler_initial_state("task"))
        await flow.run(state)

        default.complete.assert_not_awaited()
        executor.complete.assert_awaited()
        assert state.get("answer") == "final"

    async def test_default_planner_prompt_lists_executor_tools(self) -> None:
        def lookup(query: str) -> str:
            """Look up a fact."""
            return "fact"

        llm = AsyncMock()
        llm.complete = AsyncMock(
            side_effect=[
                _make_response("$1. Do it [deps: none]"),
                _make_response("done"),
                _make_response("final"),
            ]
        )

        flow = llm_compiler_flow(llm, ToolGroup(lookup), max_replans=0)
        state = State(operational=llm_compiler_initial_state("task"))
        await flow.run(state)

        plan_system = llm.complete.await_args_list[0].kwargs["system"]
        assert "- lookup:" in plan_system
        assert "{tools}" not in plan_system


class TestLLMCompilerInitialState:
    def test_creates_initial_state(self) -> None:
        init = llm_compiler_initial_state("task")
        assert init["task"] == "task"


async def _compiled(plan: str, *rest: str) -> tuple[AsyncMock, State]:
    llm = AsyncMock()
    llm.complete = AsyncMock(side_effect=[_make_response(text) for text in (plan, *rest)])
    state = State(operational=llm_compiler_initial_state("task"))
    await llm_compiler_flow(llm, ToolGroup(), max_replans=0).run(state)
    return llm, state


@pytest.mark.parametrize(
    "plan",
    [
        "$1. look",
        "$1) look [deps: none]",
        "**$1.** look [deps: none]",
        "- $1: look",
        "$1. look [Deps: none]",
        "$1. look [deps:]",
    ],
)
async def test_a_plan_is_read_in_the_shapes_models_write_it(plan: str) -> None:
    llm, state = await _compiled(plan, "found", "the answer")

    assert "$1. look: found" in str(llm.complete.await_args.args[0])
    assert state["answer"] == "the answer"


async def test_tasks_that_wait_for_each_other_fail_the_run_instead_of_vanishing() -> None:
    llm = AsyncMock()
    llm.complete = AsyncMock(return_value=_make_response("$1. a [deps: $2]\n$2. b [deps: $1]"))
    flow = llm_compiler_flow(llm, ToolGroup(), max_replans=1)

    result = await flow.run(State(operational=llm_compiler_initial_state("task")))

    assert "wait for each other" in (result.results["compile"].error or "")
    assert llm.complete.await_count == 2  # two plans, and no answer made of nothing


async def test_a_plan_with_no_tasks_is_one_task() -> None:
    llm, state = await _compiled("just look it up", "found", "the answer")

    assert "just look it up: found" in str(llm.complete.await_args.args[0])
    assert state["answer"] == "the answer"


async def test_no_task_is_left_running_when_the_budget_stops_the_run() -> None:
    plan = Response(text="$1. a [deps: none]\n$2. b [deps: none]", usage=USAGE, model=MODEL)
    llm, provider = fake_llm(plan, Reply(delay=0.05))
    flow = llm_compiler_flow(llm, ToolGroup())

    result = await flow.run(
        State(operational=llm_compiler_initial_state("task")),
        budget_policy=BudgetPolicy(max_llm_calls=2),
    )

    assert "budget_exceeded" in result.results
    assert (provider.calls, provider.live) == (2, 0)


@pytest.mark.parametrize(
    "plan",
    [
        "$1. look [deps: none]\nNotes:\n- $1: the price in dollars",
        "- $1. look\n  [deps: none]",
        "$1. look\n\nWhere:\n$1: what was found",
    ],
)
async def test_a_note_after_the_plan_is_no_task(plan: str) -> None:
    llm, state = await _compiled(plan, "found", "the answer")

    assert "$1. look: found" in str(llm.complete.await_args.args[0])
    assert state["answer"] == "the answer"


async def test_the_dependencies_may_be_on_the_line_below() -> None:
    llm, _ = await _compiled("- $1. look\n- $2. add to $1\n  [deps: $1]", "x", "y", "end")

    assert "add to x" in llm.complete.await_args_list[2].kwargs["system"]
