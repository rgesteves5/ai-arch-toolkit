"""A strategy whose inner ReAct loop fails says so: no answer made of nothing (RD09)."""

from __future__ import annotations

from typing import Any

import pytest

from ai_arch_toolkit.core import APIError, Response, Usage
from ai_arch_toolkit.toolkit.agents import Agent, AgentResult, ReasoningSpec
from tests.fake_provider import fake_llm

USAGE = Usage(input_tokens=10, output_tokens=5)


def _says(*texts: str) -> list[Response]:
    return [Response(text=text, usage=USAGE) for text in texts]


async def _run(
    strategy: str, script: list[Any], deps: dict[str, Any], **knobs: Any
) -> tuple[AgentResult, int]:
    llm, provider = fake_llm(*script)
    spec = ReasoningSpec(strategy=strategy, knobs=knobs)
    result = await Agent(spec, llm, deps=deps).run("task")
    return result, provider.calls


def _down() -> Any:
    return fake_llm(APIError(503, "the model is down"))[0]


@pytest.mark.parametrize(
    ("strategy", "script", "deps", "knobs"),
    [
        ("reflexion", ["r"], {"executor_llm": 0, "evaluator": lambda _t, _a: 0.9}, {}),
        ("self_discovery", ["a", "b", "c"], {"solver_llm": 0}, {}),
        ("generate_review", ["ACCEPT"], {"generator_llm": 0}, {}),
        ("plan_execute", ["1. do it", "made up"], {"executor_llm": 0}, {"max_replans": 0}),
        (
            "llm_compiler",
            ["$1. do it [deps: none]", "made up"],
            {"executor_llm": 0},
            {"max_replans": 0},
        ),
        (
            "lats",
            ["made up"],
            {"rollout_llm": 0, "evaluator_fn": lambda _t, _a: 0.6},
            {"max_rollouts": 2},
        ),
    ],
)
async def test_a_run_whose_inner_loop_always_fails_reports_the_error(
    strategy: str, script: list[str], deps: dict[str, Any], knobs: dict[str, Any]
) -> None:
    deps = {name: _down() if value == 0 else value for name, value in deps.items()}

    result, _ = await _run(strategy, _says(*script), deps, **knobs)

    assert any("the model is down" in error for error in result.errors)
    assert result.text == ""


async def test_a_plan_with_a_failed_step_tells_the_solver() -> None:
    executor, _ = fake_llm(*_says("found it"), APIError(503, "down"))
    llm, provider = fake_llm(*_says("1. look\n2. check", "the answer"))

    result = await Agent(
        ReasoningSpec(strategy="plan_execute", knobs={"max_replans": 0}),
        llm,
        deps={"executor_llm": executor},
    ).run("task")

    prompt = str(provider.last.messages)
    assert "Step 1: found it" in prompt
    assert "Step 2: Error: API 503: down" in prompt
    assert result.text == "the answer"


async def test_a_compiled_plan_tells_the_joiner_what_failed_and_what_never_ran() -> None:
    executor, _ = fake_llm(*_says("found it"), APIError(503, "down"))
    plan = "$1. look [deps: none]\n$2. check [deps: $1]\n$3. sum up [deps: $2]"
    llm, provider = fake_llm(*_says(plan, "the answer"))

    result = await Agent(
        ReasoningSpec(strategy="llm_compiler", knobs={"max_replans": 0}),
        llm,
        deps={"executor_llm": executor},
    ).run("task")

    prompt = str(provider.last.messages)
    assert "$1. look: found it" in prompt
    assert "$2. check: Error: API 503: down" in prompt
    assert "$3. sum up: Error: not run" in prompt
    assert result.text == "the answer"


async def test_a_failed_rollout_does_not_end_the_search() -> None:
    rollouts, _ = fake_llm(APIError(503, "down"), *_says("a good attempt"))
    llm, provider = fake_llm(*_says("solved"))
    scored: list[str] = []

    def evaluate(_task: str, answer: str) -> float:
        scored.append(answer)
        return 0.6

    result = await Agent(
        ReasoningSpec(strategy="lats", knobs={"max_rollouts": 2}),
        llm,
        deps={"rollout_llm": rollouts, "evaluator_fn": evaluate},
    ).run("task")

    assert scored == ["a good attempt"]  # nothing was scored for the attempt that failed
    assert "Best answer: a good attempt" in str(provider.last.messages)
    assert (result.text, result.errors) == ("solved", ())


async def test_a_replan_tells_the_planner_what_failed() -> None:
    executor, _ = fake_llm(APIError(503, "down"), *_says("done"))
    llm, provider = fake_llm(*_says("1. look it up", "1. ask again", "the answer"))

    await Agent(ReasoningSpec(strategy="plan_execute"), llm, deps={"executor_llm": executor}).run(
        "task"
    )

    first, second = provider.requests[0].messages, provider.requests[1].messages
    assert first == [{"role": "user", "content": "task"}]
    assert "1. look it up" in str(second) and "API 503: down" in str(second)


async def test_a_joiner_that_asks_for_a_replan_tells_the_planner_why() -> None:
    plan = "$1. look [deps: none]"
    llm, provider = fake_llm(*_says(plan, "found", "REPLAN: the date is missing", plan, "x", "ok"))

    result = await Agent(ReasoningSpec(strategy="llm_compiler"), llm).run("task")

    assert "the date is missing" in str(provider.requests[3].messages)
    assert result.text == "ok"


@pytest.mark.parametrize("reply", ["No need to replan. 4", "The replanned route is fine: 4"])
async def test_a_joiner_that_only_mentions_a_replan_answers(reply: str) -> None:
    llm, provider = fake_llm(*_says("$1. look [deps: none]", "found", reply))

    result = await Agent(ReasoningSpec(strategy="llm_compiler"), llm).run("task")

    assert (result.text, provider.calls) == (reply, 3)
