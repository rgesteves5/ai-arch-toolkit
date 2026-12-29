"""Reflexion as a Flow — retry loop with self-critique."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Unpack

from ai_arch_toolkit.core._content import Content, user
from ai_arch_toolkit.core._llm import LLM
from ai_arch_toolkit.core._state import StateSnapshot
from ai_arch_toolkit.core._step import Result, Step
from ai_arch_toolkit.core._tools._group import ToolGroup
from ai_arch_toolkit.toolkit.agents.flows._common import (
    FlowOptions,
    check_evaluator,
    check_llm_kwargs,
    score_with,
    task_text,
)
from ai_arch_toolkit.toolkit.agents.flows._keys import ANSWER, RESPONSE, TASK
from ai_arch_toolkit.toolkit.agents.flows._react import run_react
from ai_arch_toolkit.toolkit.flow._flow import Flow, FlowStep

# Keys of its own: an outer flow may have "attempts" too.
_ATTEMPTS, _TRIES_AGAIN = "reflexion_attempts", "reflexion_tries_again"


def reflexion_flow(
    llm: LLM,
    tools: ToolGroup,
    *,
    evaluator: Callable[[str, str], float],
    threshold: float = 0.7,
    max_retries: int = 3,
    system: str = "",
    max_iterations: int = 10,
    reflect_system: str = (
        "You are a reflection assistant. Analyze the previous attempt "
        "and provide specific, actionable feedback for improvement."
    ),
    llm_kwargs: dict[str, Any] | None = None,
    exec_llm: LLM | None = None,
    exec_tools: ToolGroup | None = None,
    reflect_llm: LLM | None = None,
    **options: Unpack[FlowOptions],
) -> Flow:
    """Create a Reflexion Flow — inner ReAct with evaluate + reflect retry loop.

    An attempt whose inner loop fails is an error of the ``attempt`` step, not an empty answer to
    score: the flow's ``policy`` says whether to retry it.

    Args:
        llm: Default language model.
        tools: Tool group for the inner ReAct agent.
        evaluator: Callable(task_str, answer) → score in [0, 1]; a plain function, not async.
        threshold: Minimum score to accept an answer.
        max_retries: Maximum attempts, the first included (at least 1). There is no reflection
            after the last. Out of attempts, the last one is the answer, even when an earlier
            one scored higher.
        system: Base system prompt for the inner ReAct.
        max_iterations: Max iterations for the inner ReAct per attempt.
        reflect_system: System prompt for the reflector LLM.
        llm_kwargs: Additional kwargs passed to every phase's LLM call, but not
            ``messages``, ``system`` or ``tools``, which the strategy sends itself.
        exec_llm: Override LLM for the executor (inner ReAct).
        exec_tools: Override tools for the executor.
        reflect_llm: Override LLM for the reflector.
        **options: The options of the ``Flow`` it builds (``FlowOptions``).
    """
    check_evaluator(evaluator, "evaluator")
    if max_retries < 1:
        raise ValueError(f"max_retries must be at least 1, the first attempt, got {max_retries}")
    inner_llm = exec_llm or llm
    inner_tools = exec_tools if exec_tools is not None else tools
    reflector_llm = reflect_llm or llm
    extra = check_llm_kwargs(llm_kwargs)

    async def attempt(snap: StateSnapshot) -> Result:
        """Run inner ReAct and return the answer."""
        task: str = snap.require(TASK)
        reflections: list[str] = snap.get("reflections", [])

        inner_system = system
        if reflections:
            inner_system += "\n\nPrevious reflections:\n" + "\n---\n".join(reflections)

        run = await run_react(
            inner_llm,
            inner_tools,
            task,
            system=inner_system,
            max_iterations=max_iterations,
            llm_kwargs=extra or None,
            **options,
        )
        if run.error is not None:
            return Result(error=run.error)
        return Result(
            value=run.answer,
            artifacts={
                "last_answer": run.answer,
                "last_response": run.response,
                _ATTEMPTS: snap.get(_ATTEMPTS, 0) + 1,
            },
        )

    async def evaluate(snap: StateSnapshot) -> Result:
        """Evaluate the answer against the task."""
        task: str = snap.require(TASK)
        answer: str = snap.get("last_answer", "")

        score = score_with(evaluator, "evaluator", task, answer)
        passed = score >= threshold

        # A run ends with its last attempt: the count starts again, for another on the same state.
        attempts = snap.get(_ATTEMPTS, 0)
        tries_again = not passed and attempts < max_retries
        # The attempt just scored is the answer so far, passed or not: out of retries, it stands.
        artifacts = {
            "score": score,
            "passed": passed,
            _TRIES_AGAIN: tries_again,
            _ATTEMPTS: attempts if tries_again else 0,
            ANSWER: answer,
            RESPONSE: snap.get("last_response"),
        }

        return Result(
            value=score,
            artifacts=artifacts,
            confidence=score,
        )

    async def reflect(snap: StateSnapshot) -> Result:
        """Generate reflection on low-scoring answer."""
        task: str = snap.require(TASK)
        answer: str = snap.get("last_answer", "")
        score: float = snap.get("score", 0.0)
        reflections: list[str] = list(snap.get("reflections", []))

        response = await reflector_llm.complete(
            [
                user(
                    f"Task: {task}\n\nAttempt answer: {answer}\n\n"
                    f"Score: {score:.2f} (threshold: {threshold})\n\n"
                    "Provide specific feedback for improvement."
                )
            ],
            system=reflect_system,
            **extra,
        )

        reflections.append(response.text)

        return Result(
            value=response.text,
            artifacts={"reflections": reflections},
        )

    def not_passed(snap: StateSnapshot) -> bool:
        return not snap.get("passed", False)

    def tries_again(snap: StateSnapshot) -> bool:
        return snap.get(_TRIES_AGAIN, False)

    return Flow(
        FlowStep(step=Step(name="attempt", fn=attempt), when=not_passed),
        FlowStep(step=Step(name="evaluate", fn=evaluate), when=not_passed),
        FlowStep(step=Step(name="reflect", fn=reflect), when=tries_again),
        name="reflexion",
        max_iterations=max_retries,
        **options,
    )


def reflexion_initial_state(task: Content) -> dict[str, Any]:
    """Create the initial operational state for a reflexion_flow."""
    return {
        TASK: task_text(task),
        "reflections": [],
        "passed": False,
    }
