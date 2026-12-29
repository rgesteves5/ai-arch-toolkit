"""Flow — composable orchestration of Steps."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from ai_arch_toolkit.core._metering._scope import MeterScope, RunConfig
from ai_arch_toolkit.core._policy import Policy
from ai_arch_toolkit.core._response import StreamEvent, Usage
from ai_arch_toolkit.core._state import State, StateSnapshot
from ai_arch_toolkit.core._step import Result, Step
from ai_arch_toolkit.core._sync import _run_sync
from ai_arch_toolkit.core._trace import TRACE_CAPTURE_MODES, StepTrace, Trace, TraceCapture
from ai_arch_toolkit.toolkit.budget import BudgetController, BudgetPolicy, BudgetReport
from ai_arch_toolkit.toolkit.flow._scope import Scope

if TYPE_CHECKING:
    from ai_arch_toolkit.toolkit.flow._executor import FlowExecution, SyncFlowExecution

type ConditionFn = Callable[[StateSnapshot], bool]


def _scope_report(scope: object, denied_by: str | None = None) -> BudgetReport | None:
    """Project a run's meter scope into a typed report (the single source of truth for spend);
    ``denied_by`` is the cap that refused the call that stopped the run."""
    if not isinstance(scope, MeterScope):
        return None
    policy = scope.controller.policy if isinstance(scope.controller, BudgetController) else None
    return BudgetReport.from_snapshot(scope.snapshot(), policy, denied_by=denied_by)


@dataclass(frozen=True, slots=True, kw_only=True)
class FlowStep:
    """A Step within a Flow, with its dependencies and its condition.

    Any dependency makes the flow a DAG. A step waits until every step it names has ended, and
    then runs or is skipped (G-33):

    * ``after``: each one must have succeeded;
    * ``after_any``: at least one must have succeeded, as where the paths a ``when`` split join;
    * ``after_optional``: the step runs however they ended.

    A step skipped because of its dependencies names them in its trace's ``blocked_by``.
    """

    step: Step
    after: tuple[str, ...] = ()
    after_any: tuple[str, ...] = ()
    after_optional: tuple[str, ...] = ()
    when: ConditionFn | None = None
    scope: Scope | None = None

    @property
    def dependencies(self) -> tuple[str, ...]:
        """Every step this one waits for, in the order declared."""
        return (*self.after, *self.after_any, *self.after_optional)


def _as_flow_step(item: FlowStep | Step | Flow) -> FlowStep:
    """A flow's step as given, a bare step, or a nested flow (run as a step)."""
    if isinstance(item, FlowStep):
        return item
    if isinstance(item, Step):
        return FlowStep(step=item)
    if isinstance(item, Flow):
        return FlowStep(step=item.as_step())
    raise TypeError(f"Expected FlowStep, Step, or Flow, got {type(item).__name__}")


@dataclass(frozen=True, slots=True, kw_only=True)
class FlowResult:
    """Result of a complete Flow execution."""

    state: State
    trace: Trace
    results: dict[str, Result] = field(default_factory=dict)
    meter_scope: MeterScope | None = field(default=None, repr=False, compare=False)
    denied_by: str | None = field(default=None, repr=False, compare=False)
    final_step: str | None = field(default=None, repr=False, compare=False)
    failed_step: str | None = field(default=None, repr=False, compare=False)

    @property
    def final_result(self) -> Result | None:
        """The result of the step the run ended with (skipped steps do not count).

        The last step that ran; in a DAG, whose steps end in any order, the last *declared* of
        those no other step that ran came after (``final_step``), so that it does not depend on
        which parallel step finished last.
        """
        if self.final_step is not None:
            return self.results[self.final_step]
        for st in reversed(self.trace.steps):
            if not st.skipped and st.name in self.results:
                return self.results[st.name]
        return None

    @property
    def error(self) -> str | None:
        """The error the run ended with, or ``None``.

        That of its last step; in a DAG, that of the first declared step that failed with no step
        after it taking care of the failure, through ``after_any`` or ``after_optional``
        (``failed_step``). A step allowed to fail (``on_exhausted="continue"``) is not one of
        those, but a DAG also has a last step, its last declared end: when no other failure is the
        run's and that one failed, its error is the run's, allowed or not.
        """
        if self.failed_step is not None:
            return self.results[self.failed_step].error
        final = self.final_result
        return final.error if final is not None else None

    @property
    def meter(self) -> BudgetReport | None:
        """Authoritative metered usage/cost for this run — the single source of truth.

        Projected live from the run's meter scope (``None`` only if the run was unmetered). For a
        flow run nested under an enclosing scope, this reflects the shared cumulative budget, not
        this flow alone.
        """
        return _scope_report(self.meter_scope, self.denied_by)

    @property
    def total_cost(self) -> float:
        """Known USD spend, from the meter. ``0.0`` if unmetered; see :attr:`meter` for detail."""
        report = self.meter
        return report.cost if report is not None else 0.0

    @property
    def usage(self) -> Usage:
        """Token usage from the meter (the single source of truth). Empty if unmetered."""
        if self.meter_scope is None:
            return Usage()
        s = self.meter_scope.snapshot()
        return Usage(
            input_tokens=s.input_tokens,
            output_tokens=s.output_tokens,
            cache_read_tokens=s.cache_read_tokens,
            cache_write_tokens=s.cache_write_tokens,
        )

    @property
    def total_duration(self) -> float:
        return self.trace.total_duration


@dataclass(frozen=True, slots=True, kw_only=True)
class FlowEvent:
    """Streaming event from Flow execution.

    Every ``step_start`` is followed by its step's ``step_end``, also when the run cuts the step
    short (the flow's timeout, a budget denial, an exception leaving the engine): ``step_end`` and
    ``step_skipped`` carry the step's ``step_trace``, the entry the run's trace records, with the
    reason a cut step ended in its ``error`` and ``policy_decisions`` (G-22). In a run being
    iterated, each LLM call a step makes streams: an ``llm_event`` carries one of its events and
    the call's id, ``llm_call`` (D54).
    """

    type: Literal[
        "flow_start",
        "flow_end",
        "step_start",
        "step_end",
        "step_skipped",
        "retry",
        "fallback",
        "timeout",
        "policy_decision",
        "llm_event",
    ]
    flow_name: str = ""
    step_name: str = ""
    result: Result | None = None
    error: str | None = None
    policy_decision: str | None = None
    trace: Trace | None = None
    step_trace: StepTrace | None = None
    llm_event: StreamEvent | None = None
    llm_call: str = ""


def nested_state(snapshot: StateSnapshot, operational: dict[str, Any]) -> State:
    """The state of a flow run inside a step: ``operational``, and a copy of each other layer the
    step sees (the values stay shared)."""
    return State(
        current=dict(snapshot.current),
        operational=operational,
        persistent=dict(snapshot.persistent),
        world=dict(snapshot.world),
    )


def nested_result(flow_result: FlowResult, value: Any, artifacts: dict[str, Any]) -> Result:
    """What a step that ran a flow returns: ``value`` and ``artifacts``, with the run's
    confidence, time and error.

    Its usage and cost are left out: the nested run is metered under the shared scope (the single
    source of truth), so annotating the result would count them twice in the raw trace.
    """
    return Result(
        value=value,
        artifacts=artifacts,
        confidence=flow_result.trace.confidence,
        error=flow_result.error,
        duration=flow_result.total_duration,
    )


def nested_scope(flow: Flow) -> Scope | None:
    """The scope of the step that wraps ``flow``: one that hides nothing, when the flow has its
    own.

    The nested run gives its scope to its own steps. On the wrapping step too, it would run twice
    (a ``transform`` applied to its own output) and reach the steps that declare another; and a
    wrapping step with none would take the outer flow's default.
    """
    return None if flow.scope is None else Scope()


class Flow:
    """Composable orchestration of Steps with DAG, sequential, and cyclic modes."""

    __slots__ = (
        "_budget_policy",
        "_is_dag",
        "_max_iterations",
        "_max_parallelism",
        "_name",
        "_policy",
        "_scope",
        "_steps",
        "_timeout",
        "_trace_capture",
    )

    def __init__(
        self,
        *steps: FlowStep | Step | Flow,
        name: str = "flow",
        policy: Policy | None = None,
        budget_policy: BudgetPolicy | None = None,
        scope: Scope | None = None,
        max_iterations: int | None = None,
        max_parallelism: int | None = None,
        timeout: float | None = None,
        trace_capture: TraceCapture = "keys",
    ) -> None:
        """Build a flow.

        Args:
            steps: Steps, flow steps, or nested flows (wrapped with ``as_step()``).
            name: Flow name, used in traces and events.
            policy: Default policy for every step of this flow that declares none.
            budget_policy: Cumulative runtime budget for a run of this flow.
            scope: Default scope for every step of this flow that declares none.
            max_iterations: Pass limit for cyclic flows (required when ``when`` makes it cyclic).
            max_parallelism: Max steps of this flow running at once in a DAG fan-out.
            timeout: Wall-clock limit, in seconds, for a whole run of this flow.
            trace_capture: What each step's trace records of the state it read and the result
                it returned: key names (``"keys"``), deep copies (``"full"``), or neither
                (``"none"``). See :data:`~ai_arch_toolkit.core.TraceCapture`.
        """
        self._name = name
        self._policy = policy
        self._budget_policy = budget_policy
        self._scope = scope
        self._max_iterations = max_iterations
        if max_parallelism is not None and max_parallelism < 1:
            raise ValueError(f"max_parallelism must be >= 1, got {max_parallelism}")
        self._max_parallelism = max_parallelism
        if timeout is not None and (not math.isfinite(timeout) or timeout <= 0):
            raise ValueError(f"timeout must be positive and finite, got {timeout}")
        self._timeout = timeout
        if trace_capture not in TRACE_CAPTURE_MODES:
            raise ValueError(
                f"trace_capture must be 'keys', 'full' or 'none', got {trace_capture!r}"
            )
        self._trace_capture: TraceCapture = trace_capture

        flow_steps = [_as_flow_step(s) for s in steps]
        self._validate_names(flow_steps)
        self._steps = tuple(flow_steps)

        # Determine if this is a DAG (has dependencies)
        has_deps = any(fs.dependencies for fs in flow_steps)
        has_conditions = any(fs.when is not None for fs in flow_steps)
        self._is_dag = has_deps

        # Require max_iterations when `when` conditions make a flow cyclic
        if has_conditions and not has_deps and max_iterations is None:
            raise ValueError(
                "Flow has `when` conditions without dependencies, which makes it "
                "cyclic. You must set `max_iterations` to limit the loop."
            )

        # Cycle detection for DAGs
        if self._is_dag:
            self._validate_dag(flow_steps)

    @property
    def name(self) -> str:
        return self._name

    @property
    def steps(self) -> tuple[FlowStep, ...]:
        return self._steps

    @property
    def policy(self) -> Policy | None:
        """Default policy for each step that declares none."""
        return self._policy

    @property
    def timeout(self) -> float | None:
        """Wall-clock limit, in seconds, for a whole run (``None`` = unbounded)."""
        return self._timeout

    @property
    def trace_capture(self) -> TraceCapture:
        """What each step's trace records: ``"keys"``, ``"full"`` or ``"none"``."""
        return self._trace_capture

    @property
    def budget_policy(self) -> BudgetPolicy | None:
        return self._budget_policy

    @property
    def scope(self) -> Scope | None:
        return self._scope

    @property
    def is_dag(self) -> bool:
        return self._is_dag

    @property
    def step_names(self) -> tuple[str, ...]:
        return tuple(fs.step.name for fs in self._steps)

    @property
    def max_iterations(self) -> int | None:
        return self._max_iterations

    @property
    def max_parallelism(self) -> int | None:
        """Max steps of THIS flow that run concurrently in one fan-out (`None` = unbounded)."""
        return self._max_parallelism

    async def run(
        self,
        state: State,
        *,
        budget_policy: BudgetPolicy | None = None,
        config: RunConfig | None = None,
    ) -> FlowResult:
        """Execute the flow. A per-run ``budget_policy`` overrides the construction-time one; a
        per-run ``config`` (full :class:`RunConfig` — sinks, custom pricer, retained events) takes
        precedence over both. All are ignored when this flow runs nested under an enclosing scope.

        Note: ``config`` FULLY specifies the run's meter — it does not merge with a
        ``budget_policy``. A config with no controller is measure-only, so to add sinks to a
        *budgeted* run put the controller in it: ``RunConfig(controller=BudgetController(p), …)``.
        """
        from ai_arch_toolkit.toolkit.flow._executor import execute_flow

        return await execute_flow(self, state, budget_policy=budget_policy, config=config)

    def run_sync(
        self,
        state: State,
        *,
        budget_policy: BudgetPolicy | None = None,
        config: RunConfig | None = None,
    ) -> FlowResult:
        """Synchronous wrapper for run()."""
        return _run_sync(self.run(state, budget_policy=budget_policy, config=config))

    def iter(
        self,
        state: State,
        *,
        budget_policy: BudgetPolicy | None = None,
        config: RunConfig | None = None,
    ) -> FlowExecution:
        """Iterate a run: events as they happen, then ``.result`` on the returned execution.

        ``budget_policy``/``config`` override per run (see :meth:`run`). The same engine as
        :meth:`run` executes the flow, so parallel steps, isolation, and results are identical.
        """
        from ai_arch_toolkit.toolkit.flow._executor import iter_flow

        return iter_flow(self, state, budget_policy=budget_policy, config=config)

    def iter_sync(
        self,
        state: State,
        *,
        budget_policy: BudgetPolicy | None = None,
        config: RunConfig | None = None,
    ) -> SyncFlowExecution:
        """Synchronous wrapper for :meth:`iter`; ``.result`` is set once iteration ends."""
        from ai_arch_toolkit.toolkit.flow._executor import SyncFlowExecution

        return SyncFlowExecution(
            lambda: self.iter(state, budget_policy=budget_policy, config=config)
        )

    def as_step(self, *, name: str | None = None) -> Step:
        """Wrap this Flow as a Step for composition: it works on the outer flow's state.

        It reads every key the outer state holds, and returns each one it adds or changes. An
        agent keeps its progress in that state, so agents compose with ``Agent.as_step``, which
        starts each run afresh.

        Args:
            name: The step's name, for a flow that runs more than once in the outer one (the
                flow's own name by default).
        """
        flow = self

        async def _run_flow(snapshot: StateSnapshot) -> Result:
            before = snapshot.operational
            state = nested_state(snapshot, dict(before))
            flow_result = await flow.run(state)
            final = flow_result.final_result
            changed = {
                key: value
                for key, value in state._operational.items()
                if key not in before or value is not before[key]
            }
            return nested_result(flow_result, final.value if final else None, changed)

        # No policy on the wrapper: the nested run applies its own policy and timeout, so putting
        # them here too would apply them twice (e.g. retries multiplying).
        return Step(name=name or self._name, fn=_run_flow, scope=nested_scope(self))

    @staticmethod
    def _validate_names(steps: list[FlowStep]) -> None:
        """Each step has a name of its own, and each dependency names a step, once."""
        names: set[str] = set()
        for fs in steps:
            if fs.step.name in names:
                raise ValueError(f"Duplicate step name: {fs.step.name!r}")
            names.add(fs.step.name)
        for fs in steps:
            declared: set[str] = set()
            for dep in fs.dependencies:
                if dep not in names:
                    raise ValueError(f"Step {fs.step.name!r} depends on unknown step {dep!r}")
                if dep in declared:
                    raise ValueError(
                        f"Step {fs.step.name!r} names {dep!r} more than once in its dependencies"
                    )
                declared.add(dep)

    @staticmethod
    def _validate_dag(steps: list[FlowStep]) -> None:
        """Topological sort to detect cycles."""
        adj: dict[str, list[str]] = {fs.step.name: [] for fs in steps}
        in_degree: dict[str, int] = {fs.step.name: 0 for fs in steps}
        for fs in steps:
            for dep in fs.dependencies:
                adj[dep].append(fs.step.name)
                in_degree[fs.step.name] += 1

        queue = deque(n for n, d in in_degree.items() if d == 0)
        visited = 0
        while queue:
            node = queue.popleft()
            visited += 1
            for neighbor in adj[node]:
                in_degree[neighbor] -= 1
                if in_degree[neighbor] == 0:
                    queue.append(neighbor)

        if visited != len(steps):
            raise ValueError("Flow contains a cycle in step dependencies")
