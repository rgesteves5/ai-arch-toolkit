"""An agent as a step of a larger flow: each run starts afresh and leaves its answer (RC01)."""

from __future__ import annotations

from typing import Any

import pytest

from ai_arch_toolkit.core import (
    LLM,
    Response,
    State,
    StateSnapshot,
    Step,
    Usage,
    cache,
    image,
    user,
)
from ai_arch_toolkit.core._step import Result
from ai_arch_toolkit.toolkit.agents import Agent, ReasoningSpec
from ai_arch_toolkit.toolkit.flow import Flow, FlowStep, Scope
from tests.fake_provider import FakeProvider, fake_llm

USAGE = Usage(input_tokens=10, output_tokens=5)
STRATEGIES = (
    "react",
    "completion",
    "plan_execute",
    "rewoo",
    "reflexion",
    "generate_review",
    "self_discovery",
    "llm_compiler",
    "tot",
    "lats",
)
# Read by every phase: ACCEPT ends a review, "1." is a plan step and a score, and
# "$1. ... [deps: none]" is a one-task DAG.
EVERY_PHASE = "ACCEPT\n1. Do the thing\n$1. Do the thing [deps: none]"


def _says(*texts: str) -> tuple[LLM, FakeProvider]:
    return fake_llm(*(Response(text=text, usage=USAGE) for text in texts))


def _agent(strategy: str, *texts: str, **spec: Any) -> tuple[Agent, FakeProvider]:
    llm, provider = _says(*texts)
    return Agent(ReasoningSpec(strategy=strategy, max_iterations=2, **spec), llm), provider


def _prompt(provider: FakeProvider, call: int = 0) -> str:
    return str(provider.requests[call].messages)


async def test_the_second_of_two_agents_in_sequence_answers() -> None:
    researcher, research_calls = _agent("react", "research notes")
    writer, writer_calls = _agent("react", "final article")
    state = State(operational={"messages": [user("Write about tides")]})

    result = await Flow(
        researcher.as_step(name="researcher"), writer.as_step(name="writer"), name="pipeline"
    ).run(state)

    assert (research_calls.calls, writer_calls.calls) == (1, 1)
    assert state["answer"] == "final article"
    assert state["response"].text == "final article"
    assert result.results["researcher"].value == "research notes"
    assert "Write about tides" in _prompt(writer_calls)


@pytest.mark.parametrize("second", STRATEGIES)
@pytest.mark.parametrize("first", ["react", "tot", "lats", "generate_review"])
async def test_any_strategy_runs_after_any_other(first: str, second: str) -> None:
    before, _ = _agent(first, EVERY_PHASE)
    after, calls = _agent(second, f"{EVERY_PHASE}\nthe second one's")
    state = State(operational={"task": "Write about tides"})

    result = await Flow(
        before.as_step(name="before"), after.as_step(name="after"), name="pipeline"
    ).run(state)

    assert [step.error for step in result.trace.steps] == [None, None]
    assert calls.calls >= 1
    assert "Write about tides" in _prompt(calls)
    assert "the second one's" in state["answer"]


async def test_an_agent_that_runs_twice_in_a_loop_answers_twice() -> None:
    agent, calls = _agent("react", "first", "second")

    async def count(snap: StateSnapshot) -> Result:
        return Result(artifacts={"rounds": snap.get("rounds", 0) + 1})

    def again(snap: StateSnapshot) -> bool:
        return snap.get("rounds", 0) < 2

    state = State(operational={"task": "Write about tides"})
    await Flow(
        FlowStep(step=agent.as_step(), when=again),
        FlowStep(step=Step(name="count", fn=count), when=again),
        name="loop",
        max_iterations=5,
    ).run(state)

    assert calls.calls == 2
    assert state["answer"] == "second"


async def test_the_task_is_built_from_the_state_when_asked() -> None:
    researcher, _ = _agent("react", "the moon pulls the sea")
    writer, calls = _agent("plan_execute", "1. Write")

    await Flow(
        researcher.as_step(name="researcher"),
        writer.as_step(name="writer", task=lambda snap: f"Write it up: {snap['answer']}"),
        name="pipeline",
    ).run(State(operational={"task": "Why are there tides?"}))

    assert "Write it up: the moon pulls the sea" in _prompt(calls)
    assert "Why are there tides?" not in _prompt(calls)


async def test_a_conversation_reaches_the_agent_whole() -> None:
    agent, calls = _agent("react", "blue")
    conversation = [
        user("My favourite colour is blue"),
        {"role": "assistant", "content": "Noted."},
        user("Which is it?"),
    ]

    await Flow(agent.as_step()).run(State(operational={"messages": conversation}))

    assert calls.requests[0].messages == conversation


async def test_a_strategy_that_reads_a_task_takes_the_conversations_last_question() -> None:
    agent, calls = _agent("tot", "0.9")
    conversation = [user("Hello"), {"role": "assistant", "content": "Hi."}, user("Why tides?")]

    result = await Flow(agent.as_step()).run(State(operational={"messages": conversation}))

    assert result.trace.steps[0].error is None
    assert "Why tides?" in _prompt(calls)


async def test_the_agent_leaves_only_its_answer() -> None:
    agent, _ = _agent("generate_review", "a draft", "ACCEPT")
    state = State(operational={"task": "Write", "feedback": ["the outer flow's own"]})

    result = await Flow(agent.as_step(name="write")).run(state)

    assert set(state.operational) == {"task", "feedback", "answer", "response"}
    assert state["feedback"] == ["the outer flow's own"]
    assert result.results["write"].value == state["answer"] == "a draft"


async def test_a_state_with_no_task_fails_the_step_and_says_what_is_missing() -> None:
    agent, calls = _agent("react", "never")

    result = await Flow(agent.as_step()).run(State(operational={"question": "Why?"}))

    error = result.trace.steps[0].error
    assert error is not None and "'task'" in error and "'messages'" in error
    assert calls.calls == 0


async def test_a_failed_run_leaves_the_answer_before_it() -> None:
    first, _ = _agent("react", "kept")
    broken, _ = fake_llm(RuntimeError("down"))
    second = Agent(ReasoningSpec(strategy="react"), broken)
    state = State(operational={"task": "Write"})

    result = await Flow(first.as_step(name="first"), second.as_step(name="second")).run(state)

    assert "down" in (result.trace.steps[1].error or "")
    assert state["answer"] == "kept"


async def test_a_flow_wrapped_as_an_agent_starts_from_its_own_state() -> None:
    async def shout(snap: StateSnapshot) -> Result:
        return Result(value=f"{snap.require('question')}!", artifacts={"scratch": 1})

    agent = Agent.from_flow(
        Flow(Step(name="shout", fn=shout), name="shouter"),
        init_state=lambda task: {"question": str(task)},
    )
    state = State(operational={"task": "Why"})

    await Flow(agent.as_step()).run(state)

    assert state["answer"] == "Why!"
    assert "scratch" not in state


async def test_the_other_layers_reach_the_agent() -> None:
    async def read(snap: StateSnapshot) -> Result:
        return Result(value=f"{snap.require('city')}, {snap.require('unit')}")

    agent = Agent.from_flow(Flow(Step(name="read", fn=read), name="reader"))
    state = State(operational={"task": "?"}, persistent={"city": "Lisbon"}, world={"unit": "m"})

    await Flow(agent.as_step()).run(state)

    assert state["answer"] == "Lisbon, m"


async def test_a_named_step_is_metered_and_traced_like_any_other() -> None:
    agent, _ = _agent("react", "notes")

    result = await Flow(agent.as_step(name="researcher"), agent.as_step(name="writer")).run(
        State(operational={"task": "Write"})
    )

    assert result.meter is not None and result.meter.llm_calls == 2
    assert [step.name for step in result.trace.steps] == ["researcher", "writer"]
    react = result.trace.steps[0].children
    assert [child.name for child in react] == ["react"]
    assert react[0].children  # its own steps


async def test_a_task_beside_an_old_conversation_is_asked_after_it() -> None:
    agent, calls = _agent("react", "done")
    old = [user("old question"), {"role": "assistant", "content": "old answer"}]

    await Flow(agent.as_step()).run(State(operational={"task": "DO THIS", "messages": old}))

    assert calls.requests[0].messages == [*old, user("DO THIS")]


async def test_a_task_the_conversation_already_asks_is_not_asked_twice() -> None:
    agent, calls = _agent("react", "done")
    asked = [user("old question"), {"role": "assistant", "content": "old"}, user("DO THIS")]

    await Flow(agent.as_step()).run(State(operational={"task": "DO THIS", "messages": asked}))

    assert calls.requests[0].messages == asked


async def test_a_task_already_answered_is_asked_again() -> None:
    agent, calls = _agent("react", "done")
    answered = [user("DO THIS"), {"role": "assistant", "content": "done before"}]

    await Flow(agent.as_step()).run(State(operational={"task": "DO THIS", "messages": answered}))

    assert calls.requests[0].messages == [*answered, user("DO THIS")]


@pytest.mark.parametrize("strategy", [s for s in STRATEGIES if s not in ("react", "completion")])
async def test_a_strategy_that_reads_text_refuses_an_image_before_any_call(strategy: str) -> None:
    agent, calls = _agent(strategy, EVERY_PHASE)

    with pytest.raises(ValueError, match="ImagePart"):
        await agent.run(["what is this", image(b"\x89PNG\r\n\x1a\n")])

    assert calls.calls == 0


async def test_a_task_of_text_parts_reaches_the_model_as_text() -> None:
    agent, calls = _agent("plan_execute", "1. Do it")

    await agent.run(["Write about tides", cache("Notes: the moon")])

    assert calls.requests[0].messages == [user("Write about tides\nNotes: the moon")]


async def test_a_second_agent_asks_the_question_of_an_answered_conversation() -> None:
    agent, calls = _agent("react", "done")
    answered = [user("Why tides?"), {"role": "assistant", "content": "a draft"}]

    await Flow(agent.as_step()).run(State(operational={"messages": answered}))

    assert calls.requests[0].messages == [*answered, user("Why tides?")]


async def test_a_task_the_flows_own_scope_computes_reaches_the_agent() -> None:
    async def shout(snap: StateSnapshot) -> Result:
        return Result(value=f"{snap.require('messages')[-1]['content']}!")

    scope = Scope(enrich={"task": lambda snap: snap.get("question")})
    agent = Agent.from_flow(Flow(Step(name="shout", fn=shout), name="shouter", scope=scope))

    result = await Flow(agent.as_step()).run(State(operational={"question": "Why"}))

    assert result.trace.steps[0].error is None
    assert result.results["shouter"].value == "Why!"
