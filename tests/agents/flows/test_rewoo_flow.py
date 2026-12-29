"""Tests for rewoo_flow factory."""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock

import pytest

from ai_arch_toolkit.core._response import Response, Usage
from ai_arch_toolkit.core._state import State
from ai_arch_toolkit.core._tools._group import ToolGroup
from ai_arch_toolkit.toolkit.agents.flows._rewoo import rewoo_flow, rewoo_initial_state


def _make_response(text: str = "", cost: float = 0.001) -> Response:
    return Response(
        text=text,
        usage=Usage(input_tokens=10, output_tokens=5),
        cost=cost,
    )


class TestReWOOFlow:
    async def test_plan_execute_solve(self) -> None:
        plan_text = "#E1 = search[capital of France]\n#E2 = lookup[population of #E1]"

        responses = [
            _make_response(text=plan_text),  # plan
            _make_response(text="Paris, France, population 2.1M"),  # solve
        ]

        llm = AsyncMock()
        llm.complete = AsyncMock(side_effect=responses)

        tools = AsyncMock(spec=ToolGroup)
        tools.async_execute = AsyncMock(side_effect=["Paris", "2.1 million"])
        tools.schemas = lambda: {
            "search": {
                "description": "Search",
                "parameters": {"properties": {"query": {"type": "string"}}},
            },
            "lookup": {
                "description": "Lookup",
                "parameters": {"properties": {"query": {"type": "string"}}},
            },
        }

        flow = rewoo_flow(llm, tools)
        task = "What is the population of France's capital?"
        state = State(operational=rewoo_initial_state(task))
        result = await flow.run(state)

        assert state.get("answer") is not None
        assert result.trace.flow_name == "rewoo"
        # Evidence should have been collected
        evidence = state.get("evidence", {})
        assert "#E1" in evidence
        assert "#E2" in evidence

    async def test_unknown_tool_handled(self) -> None:
        plan_text = "#E1 = unknown_tool[test]"

        llm = AsyncMock()
        llm.complete = AsyncMock(
            side_effect=[
                _make_response(text=plan_text),
                _make_response(text="Final answer"),
            ]
        )

        tools = AsyncMock(spec=ToolGroup)
        tools.schemas = lambda: {}

        flow = rewoo_flow(llm, tools)
        state = State(operational=rewoo_initial_state("test"))
        await flow.run(state)

        evidence = state.get("evidence", {})
        assert "#E1" in evidence
        assert "Error" in evidence["#E1"] or "Unknown" in evidence["#E1"]

    async def test_default_planner_prompt_lists_tools(self) -> None:
        def lookup(query: str) -> str:
            """Look up a fact."""
            return "fact"

        llm = AsyncMock()
        llm.complete = AsyncMock(
            side_effect=[
                _make_response(text="#E1 = lookup[France]"),
                _make_response(text="Final answer"),
            ]
        )

        flow = rewoo_flow(llm, ToolGroup(lookup))
        state = State(operational=rewoo_initial_state("test"))
        await flow.run(state)

        plan_system = llm.complete.await_args_list[0].kwargs["system"]
        assert "- lookup:" in plan_system
        assert "Look up a fact" in plan_system
        assert "{tools}" not in plan_system

    async def test_custom_planner_prompt_without_token_untouched(self) -> None:
        def lookup(query: str) -> str:
            """Look up a fact."""
            return "fact"

        llm = AsyncMock()
        llm.complete = AsyncMock(
            side_effect=[
                _make_response(text="no tool calls"),
                _make_response(text="Final answer"),
            ]
        )

        flow = rewoo_flow(llm, ToolGroup(lookup), planner_system="PLAN ONLY")
        state = State(operational=rewoo_initial_state("test"))
        await flow.run(state)

        assert llm.complete.await_args_list[0].kwargs["system"] == "PLAN ONLY"


class TestReWOOInitialState:
    def test_creates_initial_state(self) -> None:
        init = rewoo_initial_state("my task")
        assert init["task"] == "my task"


def _look(calls: list[str]) -> ToolGroup:
    def look(q: str) -> str:
        """Look something up."""
        calls.append(q)
        return f"<{q}>"

    return ToolGroup(look)


async def _rewoo(plan: str, **options: Any) -> tuple[list[str], AsyncMock, State]:
    calls: list[str] = []
    llm = AsyncMock()
    llm.complete = AsyncMock(side_effect=[_make_response(text=plan), _make_response(text="end")])
    state = State(operational=rewoo_initial_state("task"))
    await rewoo_flow(llm, _look(calls), **options).run(state)
    return calls, llm, state


@pytest.mark.parametrize(
    ("plan", "calls"),
    [
        ("#E1 = look[x]", ["x"]),
        ("#E1: look[x]", ["x"]),
        ("**#E1** = look[x]", ["x"]),
        ("#E1 = `look[x]`", ["x"]),
        ("#E1 = look[a[0] and b]", ["a[0] and b"]),
        ("#E1 = look[an open [ bracket]", ["an open [ bracket"]),
        ("#E1 = look[x] then #E2 = look[y]", ["x", "y"]),
        ("#E1 = look[a]\n#E2 = look[after #E1]", ["a", "after <a>"]),
        ("#E1 = look[a]\n#E2 = look[#E1: list[0]]", ["a", "<a>: list[0]"]),
    ],
)
async def test_a_plan_is_read_in_the_shapes_models_write_it(plan: str, calls: list[str]) -> None:
    assert (await _rewoo(plan))[0] == calls


@pytest.mark.parametrize("sign", [" =", ":"])
async def test_a_note_after_the_plan_is_no_call(sign: str) -> None:
    plan = f"#E1{sign} look[x]\nWhere:\n- #E1: result [the first page]"

    _, _, state = await _rewoo(plan)

    assert state["evidence"] == {"#E1": "<x>"}


async def test_a_reference_is_replaced_by_its_whole_number() -> None:
    plan = "#E1 = look[a]\n#E10 = look[b]\n#E11 = look[#E1 and #E10]"

    calls, _, _ = await _rewoo(plan)

    assert calls[-1] == "<a> and <b>"


async def test_evidence_that_looks_like_a_reference_is_left_alone() -> None:
    calls, _, _ = await _rewoo("#E1 = look[x]\n#E2 = look[#E1 / #E3]\n#E3 = look[y]")

    assert calls[1] == "<x> / #E3"


async def test_the_solver_reads_the_evidence_in_the_plans_order() -> None:
    plan = "\n".join(f"#E{n} = look[{n}]" for n in range(1, 12))

    _, llm, _ = await _rewoo(plan)

    prompt = llm.complete.await_args.args[0][0]["content"].split("Evidence:\n")[1]
    assert [line.split(":")[0] for line in prompt.splitlines()] == [f"#E{n}" for n in range(1, 12)]


async def test_the_agents_system_prompt_reaches_both_calls() -> None:
    _, llm, _ = await _rewoo("#E1 = look[x]", system="Answer in Portuguese.")

    plan, solve = (call.kwargs["system"] for call in llm.complete.await_args_list)
    assert plan.startswith("Answer in Portuguese.\n\nYou are a planning agent.")
    assert solve.startswith("Answer in Portuguese.\n\nYou are a solving agent.")


async def test_a_plan_with_no_tool_call_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    await _rewoo("I would look it up")

    assert "no tool call" in caplog.text
