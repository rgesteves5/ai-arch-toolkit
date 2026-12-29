"""A finished state is finished: what a second question on it does, and how to ask one."""

from __future__ import annotations

import pytest

from ai_arch_toolkit.core import State, ToolGroup, user
from ai_arch_toolkit.core._response import Response, Usage
from ai_arch_toolkit.toolkit.agents.flows import react_flow, react_initial_state
from tests.fake_provider import fake_llm

USAGE = Usage(input_tokens=5, output_tokens=2)


async def test_a_finished_react_state_answers_nothing_more() -> None:
    llm, provider = fake_llm(Response(text="one", usage=USAGE))
    flow = react_flow(llm, ToolGroup())
    state = State(operational=react_initial_state("q1"))
    await flow.run(state)

    again = await flow.run(state)

    assert provider.calls == 1
    assert all(step.skipped for step in again.trace.steps)
    assert (again.error, state["answer"]) == (None, "one")


@pytest.mark.parametrize("questions", [2, 3])
async def test_the_next_question_takes_the_conversation_to_a_new_state(questions: int) -> None:
    llm, provider = fake_llm(*[Response(text=f"a{n}", usage=USAGE) for n in range(questions)])
    flow = react_flow(llm, ToolGroup(), max_iterations=2)
    state = State(operational=react_initial_state("q0"))
    await flow.run(state)

    for number in range(1, questions):
        state = State(operational={"messages": [*state["messages"], user(f"q{number}")]})
        await flow.run(state)

    assert (state["answer"], state["turn"]) == (f"a{questions - 1}", 1)
    asked = [message["content"] for message in state["messages"] if message["role"] == "user"]
    assert asked == [f"q{number}" for number in range(questions)]
    assert provider.calls == questions
