"""ReAct as a Flow — cyclic LLM call + tool execution loop."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any, Unpack

from ai_arch_toolkit.core._content import Content, tool_result, user
from ai_arch_toolkit.core._llm import LLM
from ai_arch_toolkit.core._metering._admission import AdmissionDenied
from ai_arch_toolkit.core._response import Response
from ai_arch_toolkit.core._state import State, StateSnapshot
from ai_arch_toolkit.core._step import Result, Step
from ai_arch_toolkit.core._tools._group import ToolGroup
from ai_arch_toolkit.core._tools._result import ToolResult
from ai_arch_toolkit.toolkit.agents.flows._common import FlowOptions, check_llm_kwargs, nested
from ai_arch_toolkit.toolkit.agents.flows._keys import ANSWER, MESSAGES, RESPONSE
from ai_arch_toolkit.toolkit.flow._flow import Flow, FlowStep


def react_flow(
    llm: LLM,
    tools: ToolGroup,
    *,
    system: str = "",
    max_iterations: int = 10,
    parallel_tool_calls: bool = True,
    llm_kwargs: dict[str, Any] | None = None,
    final_answer_hint: bool = True,
    strip_tools_on_final: bool = False,
    show_turn_counter: bool = False,
    **options: Unpack[FlowOptions],
) -> Flow:
    """Create a ReAct Flow — cyclic LLM reasoning + tool execution.

    Args:
        llm: Language model to use.
        tools: Tool group for the agent.
        system: System prompt.
        max_iterations: Maximum reasoning iterations.
        parallel_tool_calls: Whether to execute tool calls in parallel.
        llm_kwargs: Additional kwargs passed to llm.complete(), but not ``messages``,
            ``system`` or ``tools``, which the strategy sends itself.
        final_answer_hint: On the last turn, inject a message asking the model
            to provide a final text answer without calling tools. Fixes models
            that always emit tool calls and never produce a text response.
        strip_tools_on_final: On the last turn, pass an empty ToolGroup so the
            model physically cannot call tools. More aggressive than hint alone. Not for a
            Claude model that checks the history of its thinking (Opus 5.6, Sonnet 5.6, Fable
            5.2, Mythos 5.1 and 5.2): it answers a changed tool list with a 400
            (https://platform.claude.com/docs/en/build-with-claude/preserved-thinking/prefix-checks).
        show_turn_counter: Inject a ``[Turn N/M]`` user message each turn for
            debugging and transparency. It stays in the history, so each request only adds to
            the one before.
        **options: The options of the ``Flow`` it builds (``FlowOptions``).
    """
    extra_kwargs = check_llm_kwargs(llm_kwargs)

    async def llm_call(snap: StateSnapshot) -> Result:
        """Call LLM with current messages and tools."""
        messages: list[dict[str, Any]] = snap.require(MESSAGES)
        turn: int = snap.get("turn", 0) + 1
        is_final = turn >= max_iterations

        call_messages = list(messages)

        if show_turn_counter and not is_final:
            call_messages.append(user(f"[Turn {turn}/{max_iterations}]"))

        if is_final and final_answer_hint:
            label = f"[Turn {turn}/{max_iterations} — FINAL] " if show_turn_counter else ""
            call_messages.append(
                user(
                    f"{label}This is your last turn. Provide your final answer "
                    "as text. Do not call any tools."
                )
            )

        call_tools = ToolGroup() if (is_final and strip_tools_on_final) else tools

        try:
            response = await llm.complete(
                call_messages,
                system=system or None,
                tools=call_tools,
                **extra_kwargs,
            )
        except AdmissionDenied:
            raise  # budget denial is terminal — the flow executor converts it
        except Exception as exc:
            return Result(error=str(exc))

        return Result(
            value=response,
            artifacts={
                # The counter is part of what the model answered: dropping it later would rewrite
                # the history under its thinking.
                **({MESSAGES: call_messages} if show_turn_counter and not is_final else {}),
                ANSWER: response.text,
                RESPONSE: response,
                "has_tool_calls": response.has_tool_calls,
                "needs_llm_call": False,
                "turn": turn,
            },
        )

    async def execute_tools(snap: StateSnapshot) -> Result:
        """Execute tool calls from the LLM response."""
        response = snap.require(RESPONSE)
        messages: list[dict[str, Any]] = snap.require(MESSAGES)

        tool_result_dicts: list[dict[str, Any]] = []
        structured_results: list[ToolResult] = []

        if parallel_tool_calls and len(response.tool_calls) > 1:

            async def _safe_execute(tc: Any) -> ToolResult:
                try:
                    result = await tools.async_execute(tc)
                except AdmissionDenied:
                    raise
                except Exception as exc:
                    return ToolResult.failure(
                        "runtime_error",
                        str(exc),
                        retryable=True,
                        details={"tool_name": tc.name, "exception_type": type(exc).__name__},
                    )
                if isinstance(result, ToolResult):
                    return result
                return ToolResult.success(result)

            # return_exceptions=True so a mid-batch AdmissionDenied lets the siblings FINISH (their
            # ops settle — no STARTED-op leak) before we re-raise the terminal denial.
            raw = await asyncio.gather(
                *[_safe_execute(tc) for tc in response.tool_calls], return_exceptions=True
            )
            checked: list[ToolResult] = []
            for r in raw:
                if isinstance(r, BaseException):
                    raise r  # AdmissionDenied surfaces after every sibling has completed
                checked.append(r)
            for tc, result in zip(response.tool_calls, checked, strict=True):
                structured_results.append(result)
                tool_result_dicts.append(
                    tool_result(
                        result.to_model_text(),
                        tool_use_id=tc.id,
                        name=tc.name,
                        is_error=not result.ok,
                    )
                )
        else:
            for tc in response.tool_calls:
                try:
                    result = await tools.async_execute(tc)
                except AdmissionDenied:
                    raise
                except Exception as exc:
                    result = ToolResult.failure(
                        "runtime_error",
                        str(exc),
                        retryable=True,
                        details={"tool_name": tc.name, "exception_type": type(exc).__name__},
                    )
                if not isinstance(result, ToolResult):
                    result = ToolResult.success(result)
                structured_results.append(result)
                tool_result_dicts.append(
                    tool_result(
                        result.to_model_text(),
                        tool_use_id=tc.id,
                        name=tc.name,
                        is_error=not result.ok,
                    )
                )

        updated_messages = [*messages, response.to_message(), *tool_result_dicts]

        return Result(
            value=tool_result_dicts,
            artifacts={
                MESSAGES: updated_messages,
                "has_tool_calls": False,
                "needs_llm_call": True,
                "tool_results": structured_results,
            },
        )

    def needs_llm(snap: StateSnapshot) -> bool:
        return snap.get("needs_llm_call", True)

    def has_tool_calls(snap: StateSnapshot) -> bool:
        return snap.get("has_tool_calls", False)

    return Flow(
        FlowStep(step=Step(name="llm_call", fn=llm_call), when=needs_llm),
        FlowStep(step=Step(name="execute_tools", fn=execute_tools), when=has_tool_calls),
        name="react",
        max_iterations=max_iterations,
        **options,
    )


def react_initial_state(task: Content) -> dict[str, Any]:
    """Create the initial operational state for a react_flow.

    Returns:
        Dict suitable for State(operational=...).
    """
    return {
        MESSAGES: [user(task)],
        "has_tool_calls": False,
    }


@dataclass(frozen=True, slots=True)
class ReactRun:
    """How a ReAct loop run inside another flow's step ended."""

    answer: str
    response: Response | None
    failed: bool
    """A step of the loop ended in error."""


async def run_react(
    llm: LLM,
    tools: ToolGroup,
    task: Content,
    *,
    system: str,
    max_iterations: int,
    llm_kwargs: dict[str, Any] | None,
    **options: Unpack[FlowOptions],
) -> ReactRun:
    """Run a ReAct loop on ``task`` inside a step of an outer flow, and read how it ended.

    ``options`` are the outer flow's; the loop takes what ``nested`` passes on (the trace
    capture), so its steps are recorded, as the outer step's children, like the outer ones. It
    runs under the outer run's meter scope: its calls count against the same budget, and the
    outer deadline covers it.
    """
    flow = react_flow(
        llm,
        tools,
        system=system,
        max_iterations=max_iterations,
        llm_kwargs=llm_kwargs,
        **nested(options),
    )
    state = State(operational=react_initial_state(task))
    result = await flow.run(state)
    response = state.get(RESPONSE)
    return ReactRun(
        answer=state.get(ANSWER, ""),
        response=response if isinstance(response, Response) else None,
        failed=any(step.error is not None for step in result.trace.steps if not step.skipped),
    )
