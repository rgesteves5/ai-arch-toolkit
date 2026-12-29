"""LLMCompiler as a Flow — Plan DAG → Parallel execute → Join, with optional replan."""

from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass
from typing import Any, Unpack

from ai_arch_toolkit.core._content import Content, user
from ai_arch_toolkit.core._llm import LLM
from ai_arch_toolkit.core._state import StateSnapshot
from ai_arch_toolkit.core._step import Result, Step
from ai_arch_toolkit.core._tools._group import ToolGroup
from ai_arch_toolkit.toolkit.agents.flows._common import (
    FlowOptions,
    check_llm_kwargs,
    first_word,
    substitute_tools,
    task_text,
)
from ai_arch_toolkit.toolkit.agents.flows._keys import ANSWER, RESPONSE, TASK
from ai_arch_toolkit.toolkit.agents.flows._react import run_react
from ai_arch_toolkit.toolkit.flow._flow import Flow

# "$1. text [deps: $2]", with the dependencies on that line or the next; the number may be bold and
# end in ")" or ":".
_TASK_RE = re.compile(
    r"\$(?P<id>\d+)(?:\*\*|__)?[.):](?:\*\*|__)?\s+(?P<text>.+?)\s*\[deps:\s*(?P<deps>.*?)\]",
    re.IGNORECASE,
)
# A line "$1. text" that gives no dependencies, also after a bullet.
_ALONE_RE = re.compile(
    r"^(?!.*\[deps:)[^\S\n]*(?:[-*+]\s+)?(?:\*\*|__)?"
    r"\$(?P<id>\d+)(?:\*\*|__)?[.):](?:\*\*|__)?[^\S\n]+(?P<text>\S.*)$",
    re.MULTILINE | re.IGNORECASE,
)
_REF_RE = re.compile(r"\$(\d+)")


@dataclass(slots=True)
class _DAGTask:
    """A task in the compiler DAG."""

    id: int
    description: str
    deps: tuple[int, ...]
    result: str = ""
    done: bool = False
    failed: bool = False

    def give_up(self, reason: str) -> None:
        self.failed = True
        self.result = f"Error: not run: {reason}"


def _parse_plan(text: str) -> list[_DAGTask]:
    """The plan's tasks. A plan that names none is one task, whole; an empty one has none.

    A line without dependencies is a task only when no other names its number: a note after the
    plan (``$1: the price in dollars``) speaks of a task, and is none.
    """
    found = {
        match.start("id"): _DAGTask(
            id=int(match["id"]),
            description=match["text"],
            deps=tuple(int(ref) for ref in _REF_RE.findall(match["deps"])),
        )
        for match in _TASK_RE.finditer(text)
    }
    named = {t.id for t in found.values()}
    for match in _ALONE_RE.finditer(text):
        if (task_id := int(match["id"])) not in named:
            named.add(task_id)
            found[match.start("id")] = _DAGTask(
                id=task_id, description=match["text"].strip(), deps=()
            )
    dag = [found[place] for place in sorted(found)]
    if not dag and text.strip():
        dag = [_DAGTask(id=1, description=text.strip(), deps=())]
    known = {t.id for t in dag}
    for t in dag:
        missing = [f"${dep}" for dep in t.deps if dep not in known]
        if missing:
            t.give_up(f"the plan has no {', '.join(missing)}")
    return dag


def _failure(dag: list[_DAGTask]) -> str:
    """Why a plan in which no task succeeded failed: its first task's reason."""
    if not dag:
        return "the planner returned an empty plan"
    return f"every task of the plan failed: {dag[0].result.removeprefix('Error: ')}"


def _results(dag: list[_DAGTask]) -> str:
    return "\n".join(f"${t.id}. {t.description}: {t.result}" for t in dag)


def _ready_tasks(dag: list[_DAGTask]) -> list[_DAGTask]:
    """Find tasks ready to execute (all deps done, not yet done itself)."""
    done_ids = {t.id for t in dag if t.done}
    failed_ids = {t.id for t in dag if t.failed}
    ready: list[_DAGTask] = []

    for t in dag:
        if t.done or t.failed:
            continue
        failed_deps = [f"${d}" for d in t.deps if d in failed_ids]
        if failed_deps:
            t.give_up(f"it depends on {', '.join(failed_deps)}, which failed")
            continue
        if all(d in done_ids for d in t.deps):
            ready.append(t)

    return ready


def llm_compiler_flow(
    llm: LLM,
    tools: ToolGroup,
    *,
    system: str = "",
    max_replans: int = 2,
    max_react_iterations: int = 3,
    planner_system: str = (
        "You are a planning agent. Break the task into a DAG of subtasks.\n"
        "Format each task as:\n$1. Task description [deps: none]\n"
        "$2. Task description [deps: $1]\n$3. Task description [deps: $1, $2]\n"
        "Use $N references for dependencies.\n\n"
        "Available tools:\n{tools}"
    ),
    joiner_system: str = (
        "You are a synthesis agent. Given the task and results from all "
        "subtasks, provide the final answer.\n"
        "If the results are insufficient, start your response with REPLAN "
        "followed by what needs to change."
    ),
    llm_kwargs: dict[str, Any] | None = None,
    planner_llm: LLM | None = None,
    exec_llm: LLM | None = None,
    exec_tools: ToolGroup | None = None,
    joiner_llm: LLM | None = None,
    **options: Unpack[FlowOptions],
) -> Flow:
    """Create an LLMCompiler Flow — plan DAG, parallel execute, join/replan.

    The plan-execute-join cycle with replanning is handled internally in a
    single step. The flow is sequential: compile → (result with answer).
    A replan sends the planner the plan and what it gave. The joiner reads the error of a
    subtask that failed, or never ran, in the place of its result; when none succeeded
    there is nothing to join: the planner is asked again, and after the last plan
    ``compile`` fails with the error. ``llm_kwargs`` apply to every phase's LLM calls;
    ``planner_llm``/``exec_llm``/``exec_tools``/``joiner_llm`` override the default LLM and
    tools per phase. A ``{tools}`` token in ``planner_system`` is replaced with
    the executor's rendered tool catalog; a prompt without the token is never
    modified.

    ``[deps: $1]`` only sets the order: a subtask reads the result of ``$1`` where its text says
    ``$1``. Under a ``policy`` with retries, a retry of ``compile`` repeats everything: the plan,
    the subtasks and their tools.

    ``options`` are the options of the ``Flow`` it builds (``FlowOptions``).
    """
    plan_llm = planner_llm or llm
    inner_llm = exec_llm or llm
    inner_tools = exec_tools if exec_tools is not None else tools
    join_llm = joiner_llm or llm
    extra = check_llm_kwargs(llm_kwargs)
    plan_system = substitute_tools(planner_system, inner_tools)

    async def compile(snap: StateSnapshot) -> Result:
        """Plan DAG, execute in parallel, join — with optional replanning."""
        task: str = snap.require(TASK)

        request = task
        error = ""

        for _replan in range(max_replans + 1):
            # PLAN, again with what the last one gave when it was not enough
            response = await plan_llm.complete([user(request)], system=plan_system, **extra)
            dag = _parse_plan(response.text)

            # EXECUTE
            while True:
                ready = _ready_tasks(dag)
                if not ready:
                    break

                async def _run_one(
                    t: _DAGTask,
                    dag_ref: list[_DAGTask] = dag,
                ) -> None:
                    # One pass over whole references, so $1 leaves $10 alone.
                    results = {other.id: other.result for other in dag_ref if other.done}
                    desc = _REF_RE.sub(
                        lambda ref: results.get(int(ref.group(1)), ref.group(0)), t.description
                    )

                    inner_system = system
                    if inner_system:
                        inner_system += "\n\n"
                    inner_system += f"Subtask: {desc}"

                    run = await run_react(
                        inner_llm,
                        inner_tools,
                        task,
                        system=inner_system,
                        max_iterations=max_react_iterations,
                        llm_kwargs=extra or None,
                        **options,
                    )
                    t.result = run.outcome
                    t.done = True
                    t.failed = run.error is not None

                # Every subtask ends before the first exception goes on (the budget's denial): one
                # left running would spend and act after the run is over.
                for ended in await asyncio.gather(
                    *[_run_one(t) for t in ready], return_exceptions=True
                ):
                    if isinstance(ended, BaseException):
                        raise ended

            for t in dag:
                if not t.done and not t.failed:
                    t.give_up("the tasks it depends on wait for each other")
            previous = f"Previous plan:\n{response.text}\n\nResults:\n{_results(dag)}"
            if all(t.failed for t in dag):  # nothing to join
                error = _failure(dag)
                request = f"{task}\n\nA previous plan failed. Make another.\n\n{previous}"
                continue

            # JOIN
            join_response = await join_llm.complete(
                [user(f"Task: {task}\n\nResults:\n{_results(dag)}")],
                system=joiner_system,
                **extra,
            )

            if first_word(join_response.text) != "REPLAN" or _replan >= max_replans:
                return Result(
                    value=join_response.text,
                    artifacts={
                        ANSWER: join_response.text,
                        RESPONSE: join_response,
                    },
                )

            request = (
                f"{task}\n\nA previous plan was not enough. Make another.\n\n{previous}\n\n"
                f"What it lacked:\n{join_response.text}"
            )

        return Result(error=error)

    return Flow(
        Step(name="compile", fn=compile),
        name="llm_compiler",
        **options,
    )


def llm_compiler_initial_state(task: Content) -> dict[str, Any]:
    """Create the initial operational state for a llm_compiler_flow."""
    return {TASK: task_text(task)}
