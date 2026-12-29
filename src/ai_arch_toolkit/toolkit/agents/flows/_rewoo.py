"""ReWOO as a Flow — Plan → Execute → Solve, three sequential phases."""

from __future__ import annotations

import logging
import re
from itertools import zip_longest
from typing import Any, Unpack

from ai_arch_toolkit.core._content import Content, user
from ai_arch_toolkit.core._exceptions import error_text
from ai_arch_toolkit.core._llm import LLM
from ai_arch_toolkit.core._metering._admission import AdmissionDenied
from ai_arch_toolkit.core._response import ToolCall
from ai_arch_toolkit.core._state import StateSnapshot
from ai_arch_toolkit.core._step import Result, Step
from ai_arch_toolkit.core._tools._group import ToolGroup
from ai_arch_toolkit.toolkit.agents.flows._common import (
    FlowOptions,
    check_llm_kwargs,
    substitute_tools,
    task_text,
    with_system,
)
from ai_arch_toolkit.toolkit.agents.flows._keys import ANSWER, RESPONSE, TASK
from ai_arch_toolkit.toolkit.flow._flow import Flow

logger = logging.getLogger(__name__)

# "#E1 = tool[", also with ":" and with the bold or the backticks a model may add.
_CALL_RE = re.compile(r"#E(\d+)[\s*_`]*([=:])[\s*`]*([\w.-]+)\s*\[")
_REF_RE = re.compile(r"#E\d+")


def _parse_calls(plan: str) -> list[tuple[str, str, str]]:
    """The plan's calls, in order: each one's number, tool and argument.

    An argument ends at the bracket that closes the one before it, so ``look[a[0]]`` is whole; one
    whose brackets do not pair ends at the first that closes. ``#E1: word [`` is a call only when
    nothing else gives ``#E1``: after a plan it is a note.
    """
    given = {match.group(1) for match in _CALL_RE.finditer(plan) if match.group(2) == "="}
    opened: list[re.Match[str]] = []
    for match in _CALL_RE.finditer(plan):
        if match.group(2) == "=" or match.group(1) not in given:
            given.add(match.group(1))
            opened.append(match)
    calls: list[tuple[str, str, str]] = []
    for match, following in zip_longest(opened, opened[1:]):
        limit = len(plan) if following is None else following.start()
        end = _closing(plan, match.end(), limit)
        if end is not None:
            calls.append((match.group(1), match.group(3), plan[match.end() : end]))
    return calls


def _closing(plan: str, start: int, limit: int) -> int | None:
    """Where the argument opened just before ``start`` ends, or ``None`` when it does not before
    ``limit``."""
    depth = 1
    for index in range(start, limit):
        depth += {"[": 1, "]": -1}.get(plan[index], 0)
        if depth == 0:
            return index
    first = plan.find("]", start, limit)
    return first if first >= 0 else None


def rewoo_flow(
    llm: LLM,
    tools: ToolGroup,
    *,
    system: str = "",
    planner_system: str = (
        "You are a planning agent. Break the task into steps.\n"
        "For each step, specify a tool call in the format:\n"
        "#E1 = ToolName[argument]\n#E2 = ToolName[argument using #E1]\n"
        "You can reference previous evidence with #E{n}.\n\n"
        "Available tools:\n{tools}"
    ),
    solver_system: str = (
        "You are a solving agent. Given the task and evidence from "
        "executed steps, provide the final answer."
    ),
    llm_kwargs: dict[str, Any] | None = None,
    planner_llm: LLM | None = None,
    solver_llm: LLM | None = None,
    **options: Unpack[FlowOptions],
) -> Flow:
    """Create a ReWOO Flow — Plan with evidence placeholders, Execute, Solve.

    Args:
        llm: Default language model.
        tools: Tool group for execution.
        system: The agent's own system prompt, sent before each phase's.
        planner_system: System prompt for the planner phase; a ``{tools}`` token
            is replaced with the rendered tool catalog (a prompt without the
            token is never modified).
        solver_system: System prompt for the solver phase.
        llm_kwargs: Additional kwargs passed to every phase's LLM call, but not
            ``messages``, ``system`` or ``tools``, which the strategy sends itself.
        planner_llm: Override LLM for planning.
        solver_llm: Override LLM for solving.
        **options: The options of the ``Flow`` it builds (``FlowOptions``).
    """
    plan_llm = planner_llm or llm
    solve_llm = solver_llm or llm
    extra = check_llm_kwargs(llm_kwargs)

    # Tool schemas drive execution-time argument mapping; the planner prompt's
    # "{tools}" token resolves against the same group.
    tool_schemas: dict[str, dict[str, Any]] = {}
    if hasattr(tools, "definitions"):
        tool_schemas = {d["name"]: d for d in tools.definitions}
    plan_system = with_system(system, substitute_tools(planner_system, tools))
    solve_system = with_system(system, solver_system)

    async def plan(snap: StateSnapshot) -> Result:
        """Generate a plan with #E{n} evidence placeholders."""
        task: str = snap.require(TASK)

        response = await plan_llm.complete([user(task)], system=plan_system, **extra)
        plan_text = response.text

        plan_steps = _parse_calls(plan_text)
        if not plan_steps:
            logger.warning(
                "The ReWOO plan has no tool call (#E1 = tool[argument]): the solver answers "
                "from the plan alone"
            )

        return Result(
            value=plan_text,
            artifacts={
                "plan_text": plan_text,
                "plan_steps": plan_steps,
                "evidence": {},
            },
        )

    async def execute(snap: StateSnapshot) -> Result:
        """Execute plan steps sequentially, substituting evidence references."""
        plan_steps: list[tuple[str, str, str]] = snap.require("plan_steps")
        evidence: dict[str, str] = dict(snap.get("evidence", {}))

        for eid, tool_name, raw_args in plan_steps:
            # One pass over whole references: #E1 leaves #E10 alone, and evidence that has the
            # form of a reference is not replaced in turn.
            args = _REF_RE.sub(lambda ref: evidence.get(ref.group(), ref.group()), raw_args)

            # Execute tool
            try:
                if tool_name not in tool_schemas:
                    result_str = f"Error: Unknown tool '{tool_name}'"
                else:
                    schema = tool_schemas[tool_name]
                    params = schema.get("parameters", schema.get("input_schema", {}))
                    props = params.get("properties", {})
                    first_param = next(iter(props), "input")

                    tc = ToolCall(
                        id=f"rewoo_e{eid}",
                        name=tool_name,
                        input={first_param: args.strip()},
                    )
                    exec_result = await tools.async_execute(tc)
                    result_str = exec_result.to_model_text()
            except AdmissionDenied:
                raise  # budget denial is terminal — the flow executor converts it
            except Exception as exc:
                result_str = f"Error: {error_text(exc)}"

            evidence[f"#E{eid}"] = result_str

        return Result(
            value=evidence,
            artifacts={"evidence": evidence},
        )

    async def solve(snap: StateSnapshot) -> Result:
        """Synthesize final answer from task and evidence."""
        task: str = snap.require(TASK)
        evidence: dict[str, str] = snap.get("evidence", {})
        plan_text: str = snap.get("plan_text", "")

        evidence_block = "\n".join(f"{k}: {v}" for k, v in evidence.items())

        response = await solve_llm.complete(
            [user(f"Task: {task}\n\nPlan:\n{plan_text}\n\nEvidence:\n{evidence_block}")],
            system=solve_system,
            **extra,
        )

        return Result(
            value=response.text,
            artifacts={ANSWER: response.text, RESPONSE: response},
        )

    return Flow(
        Step(name="plan", fn=plan),
        Step(name="execute", fn=execute),
        Step(name="solve", fn=solve),
        name="rewoo",
        **options,
    )


def rewoo_initial_state(task: Content) -> dict[str, Any]:
    """Create the initial operational state for a rewoo_flow."""
    return {TASK: task_text(task)}
