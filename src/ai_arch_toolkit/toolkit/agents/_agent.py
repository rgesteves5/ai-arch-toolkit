"""Agent — a configured reasoning unit you can run, stream, or compose."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from ai_arch_toolkit.core._content import Content, user
from ai_arch_toolkit.core._llm import LLM
from ai_arch_toolkit.core._metering._scope import RunConfig
from ai_arch_toolkit.core._response import Response, Usage
from ai_arch_toolkit.core._state import State, StateSnapshot
from ai_arch_toolkit.core._step import Result, Step
from ai_arch_toolkit.core._sync import _run_sync
from ai_arch_toolkit.core._tools._group import ToolGroup
from ai_arch_toolkit.toolkit.agents._compile import build_flow, initial_state, read_answer
from ai_arch_toolkit.toolkit.agents._spec import ReasoningSpec
from ai_arch_toolkit.toolkit.agents.flows._keys import ANSWER, MESSAGES, RESPONSE, TASK
from ai_arch_toolkit.toolkit.budget import BudgetPolicy, BudgetReport
from ai_arch_toolkit.toolkit.flow._executor import FlowExecution, SyncFlowExecution
from ai_arch_toolkit.toolkit.flow._flow import (
    Flow,
    FlowEvent,
    FlowResult,
    nested_result,
    nested_scope,
    nested_state,
)
from ai_arch_toolkit.toolkit.flow._scope import apply_scope

__all__ = ["Agent", "AgentExecution", "AgentResult", "SyncAgentExecution"]


@dataclass(frozen=True, slots=True, kw_only=True)
class AgentResult:
    """Outcome of one Agent run. ``usage``/``cost``/``report`` are meter-derived (the truth)."""

    text: str
    response: Response | None
    flow_result: FlowResult
    usage: Usage = field(default_factory=Usage)
    cost: float = 0.0
    report: BudgetReport | None = None
    errors: tuple[str, ...] = ()


class Agent:
    """A configured reasoning unit: a ReasoningSpec bound to an LLM and tools.

    The compiled Flow is built once and reused across ``run`` calls. For a Flow
    you built yourself (any composition of Steps), use ``Agent.from_flow``.
    """

    __slots__ = ("_flow", "_make_state")

    def __init__(
        self,
        spec: ReasoningSpec,
        llm: LLM,
        tools: ToolGroup | None = None,
        *,
        deps: Mapping[str, Any] | None = None,
    ) -> None:
        self._flow = build_flow(spec, llm, tools if tools is not None else ToolGroup(), deps=deps)
        self._make_state: Callable[[Content], dict[str, Any]] = lambda task: initial_state(
            spec, task
        )

    @classmethod
    def from_flow(
        cls,
        flow: Flow,
        *,
        init_state: dict[str, Any] | Callable[[Content], dict[str, Any]] | None = None,
    ) -> Agent:
        """Wrap an arbitrary Flow as an Agent (the escape hatch for full freedom).

        ``init_state`` builds the per-task operational state: a callable mapping
        the task to a dict, a fixed dict (task ignored), or ``None`` for the
        default ``{"messages": [user(task)]}``.
        """
        agent = cls.__new__(cls)
        agent._flow = flow
        if init_state is None:
            agent._make_state = lambda task: {MESSAGES: [user(task)]}
        elif callable(init_state):
            agent._make_state = init_state
        else:
            fixed = dict(init_state)
            agent._make_state = lambda _task: dict(fixed)
        return agent

    @property
    def flow(self) -> Flow:
        """The compiled Flow backing this agent."""
        return self._flow

    async def run(
        self,
        task: Content,
        *,
        budget_policy: BudgetPolicy | None = None,
        config: RunConfig | None = None,
    ) -> AgentResult:
        """Run the agent on one task and return a structured result.

        A per-run ``budget_policy`` caps this run (overriding any budget baked into
        the backing flow). A per-run ``config`` fully specifies the run's meter — sinks,
        redactor, pricer, retained events, controller — and takes precedence over
        ``budget_policy``; put a ``BudgetController`` in it to keep a budget. Both are
        ignored when the agent runs nested under an enclosing metered scope, which
        shares one cumulative budget.
        """
        state = State(operational=self._make_state(task))
        flow_result = await self._flow.run(state, budget_policy=budget_policy, config=config)
        return _agent_result(flow_result)

    def run_sync(
        self,
        task: Content,
        *,
        budget_policy: BudgetPolicy | None = None,
        config: RunConfig | None = None,
    ) -> AgentResult:
        """Synchronous wrapper for ``run``."""
        return _run_sync(self.run(task, budget_policy=budget_policy, config=config))

    def iter(
        self,
        task: Content,
        *,
        budget_policy: BudgetPolicy | None = None,
        config: RunConfig | None = None,
    ) -> AgentExecution:
        """Iterate one task: flow events as they happen, then ``.result`` (an ``AgentResult``).

        ``budget_policy`` and ``config`` work as in ``run``.
        """
        state = State(operational=self._make_state(task))
        return AgentExecution(self._flow.iter(state, budget_policy=budget_policy, config=config))

    def iter_sync(
        self,
        task: Content,
        *,
        budget_policy: BudgetPolicy | None = None,
        config: RunConfig | None = None,
    ) -> SyncAgentExecution:
        """Synchronous wrapper for :meth:`iter`; ``.result`` is set once iteration ends."""
        state = State(operational=self._make_state(task))
        return SyncAgentExecution(
            self._flow.iter_sync(state, budget_policy=budget_policy, config=config)
        )

    def as_step(
        self,
        *,
        name: str | None = None,
        task: Callable[[StateSnapshot], Content] | None = None,
    ) -> Step:
        """Wrap this agent as a Step of a larger Flow, where it answers one task per run.

        Each run starts from the agent's own initial state, not from what another agent, or an
        earlier run of this one, left in the outer flow's. It sees the outer state's other layers
        (``current``, ``persistent``, ``world``), and leaves only its answer: the text under
        ``"answer"`` (also the step's value) and the ``Response`` behind it under ``"response"``.

        Args:
            name: The step's name, unique in the outer flow: two agents of one strategy need one
                each (the strategy's name by default).
            task: Builds the task from the outer state, for an agent that works on what an
                earlier step left (``lambda snap: f"Review this: {snap['answer']}"``). Without
                it, the task is the outer state's ``"task"``, or the last user message of its
                ``"messages"``; a strategy that reads a conversation (``react``, ``completion``)
                takes ``"messages"`` whole when there is one, with the ``"task"`` asked at its
                end unless it is what the conversation is waiting for.
        """
        flow = self._flow

        async def run_agent(snapshot: StateSnapshot) -> Result:
            if task is not None:
                operational = self._make_state(task(snapshot))
            else:
                operational = self._state_from(snapshot)
            state = nested_state(snapshot, operational)
            flow_result = await flow.run(state)
            text, response = read_answer(state, flow_result)
            final = flow_result.final_result
            answered = ANSWER in state or final is None or final.error is None
            artifacts = {ANSWER: text, RESPONSE: response} if answered else {}
            return nested_result(flow_result, text, artifacts)

        return Step(name=name or flow.name, fn=run_agent, scope=nested_scope(flow))

    def _state_from(self, snapshot: StateSnapshot) -> dict[str, Any]:
        """The agent's initial state for the task an outer flow's state holds."""
        conversation = snapshot.get(MESSAGES)
        content = snapshot.get(TASK)
        asked = _last_question(conversation or ())
        if content is None and asked is None and self._flow.scope is not None:
            # A task the flow's own scope computes: its steps see it, this one does not.
            content = apply_scope(snapshot, self._flow.scope).get(TASK)
        waiting = content in (None, asked) and not _is_answered(conversation or ())
        if content is None:
            content = asked
        if content is None:
            raise KeyError(
                f"the agent finds no task: the state has no {TASK!r}, nor a user message in "
                f"{MESSAGES!r}. Set one, or build the task with as_step(task=...). Available "
                f"keys: {sorted(snapshot.keys())}"
            )
        state = self._make_state(content)
        if conversation and state.get(MESSAGES) == [user(content)]:
            # It reads a conversation: it takes it whole, and the task after it.
            state[MESSAGES] = [*conversation, *([] if waiting else [user(content)])]
        return state


def _last_question(conversation: Sequence[Mapping[str, Any]]) -> Content | None:
    """The content of the last user message, or ``None`` without one."""
    asked = (message["content"] for message in reversed(conversation) if _is_user(message))
    return next(asked, None)


def _is_answered(conversation: Sequence[Mapping[str, Any]]) -> bool:
    """Whether a conversation ends in the assistant's words: nothing in it waits for an answer."""
    return bool(conversation) and conversation[-1].get("role") == "assistant"


def _is_user(message: Mapping[str, Any]) -> bool:
    return message.get("role") == "user" and message.get("content") is not None


class AgentExecution:
    """An agent run being iterated: flow events as they happen, then its :class:`AgentResult`.

    Behaves like :class:`~ai_arch_toolkit.toolkit.flow.FlowExecution`: nothing runs until the first
    event is requested, ``result`` is ``None`` until the run has finished, and a ``break`` does not
    stop a run that is still referenced — :meth:`aclose` or ``async with`` does.
    """

    __slots__ = ("_execution", "_result")

    def __init__(self, execution: FlowExecution) -> None:
        self._execution = execution
        self._result: AgentResult | None = None

    def __aiter__(self) -> AgentExecution:
        return self

    async def __anext__(self) -> FlowEvent:
        return await self._execution.__anext__()

    async def aclose(self) -> None:
        """Stop the run: cancel the steps still running and close its meter."""
        await self._execution.aclose()

    async def __aenter__(self) -> AgentExecution:
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.aclose()

    @property
    def result(self) -> AgentResult | None:
        """The finished run's result, or ``None`` while it is running or if it was abandoned."""
        if self._result is None and self._execution.result is not None:
            self._result = _agent_result(self._execution.result)
        return self._result


class SyncAgentExecution:
    """Synchronous counterpart of :class:`AgentExecution`; the run happens on a background loop.

    Behaves like :class:`~ai_arch_toolkit.toolkit.flow.SyncFlowExecution`: nothing runs until the
    first event is requested, ``result`` is ``None`` until the run's ``flow_end`` has been
    received, and a ``break`` does not stop a run that is still referenced — :meth:`close`,
    ``with``, or letting it go does.
    """

    __slots__ = ("_execution", "_result")

    def __init__(self, execution: SyncFlowExecution) -> None:
        self._execution = execution
        self._result: AgentResult | None = None

    def __iter__(self) -> SyncAgentExecution:
        return self

    def __next__(self) -> FlowEvent:
        return next(self._execution)

    def close(self) -> None:
        """Stop the run: the background run is cancelled and its meter closed."""
        self._execution.close()

    def __enter__(self) -> SyncAgentExecution:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    @property
    def result(self) -> AgentResult | None:
        """The finished run's result, or ``None`` while it is running or if it was abandoned."""
        if self._result is None and self._execution.result is not None:
            self._result = _agent_result(self._execution.result)
        return self._result


def _agent_result(flow_result: FlowResult) -> AgentResult:
    text, response = read_answer(flow_result.state, flow_result)
    # A cyclic flow can execute the same named step more than once. ``results`` keeps only the
    # latest result per name, so derive errors from the trace or an earlier failed turn would
    # disappear after a later success.
    errors = tuple(record.error for record in flow_result.trace.steps if record.error)
    report = flow_result.meter  # meter-derived (single source of truth); snapshot once, reuse
    return AgentResult(
        text=text,
        response=response,
        flow_result=flow_result,
        usage=flow_result.usage,
        cost=report.cost if report is not None else 0.0,
        report=report,
        errors=errors,
    )
