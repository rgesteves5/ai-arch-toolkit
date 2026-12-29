"""Flow executor — one engine behind ``run()`` and ``iter()``: sequential, cyclic, and DAG modes.

The engine is a single async generator. Every step runs in its own task, and the events a step
produces while it runs (its start, retries, timeouts, fallbacks) are delivered as they happen.
Between steps the engine only moves on when the consumer asks for the next event, so an abandoned
iteration stops where it was left. ``run()`` drains the generator; ``iter()`` hands it to the
caller. Closing or abandoning an iteration cancels the steps still running and closes the run's
meter. The run's ``timeout`` is enforced with bounded waits, never with a cancel scope held
across a ``yield``.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import threading
import time
from collections import deque
from collections.abc import AsyncGenerator, Callable, Iterator
from contextvars import ContextVar
from dataclasses import replace
from typing import Any

from ai_arch_toolkit.core._llm_events import llm_events_to
from ai_arch_toolkit.core._metering._admission import AdmissionDenied, MeterSnapshot
from ai_arch_toolkit.core._metering._scope import (
    MeterScope,
    RunConfig,
    bind_meter,
    current_meter,
    current_span_id,
)
from ai_arch_toolkit.core._response import StreamEvent
from ai_arch_toolkit.core._state import State, StateSnapshot
from ai_arch_toolkit.core._step import Result
from ai_arch_toolkit.core._step_engine import execute_step
from ai_arch_toolkit.core._sync import _run_sync, _stream_sync
from ai_arch_toolkit.core._trace import (
    DependencyOutcome,
    PolicyDecision,
    StepTrace,
    Trace,
    TraceCapture,
    capture_result,
    copy_state,
)
from ai_arch_toolkit.toolkit.budget import BudgetController, BudgetPolicy, BudgetReport
from ai_arch_toolkit.toolkit.flow._flow import (
    Flow,
    FlowEvent,
    FlowResult,
    FlowStep,
    _scope_report,
)
from ai_arch_toolkit.toolkit.flow._scope import apply_scope

__all__ = [
    "FlowExecution",
    "SyncFlowExecution",
    "execute_flow",
    "execute_flow_sync",
    "iter_flow",
]

type _StepTask = asyncio.Task[tuple[Result, StepTrace]]

# Where a running step collects the traces of flows run inside it (``as_step()`` wrappers and
# strategies that call ``inner.run()``), so they can be linked as that step's children.
_child_traces: ContextVar[list[StepTrace] | None] = ContextVar(
    "ai_arch_flow_child_traces", default=None
)


# --------------------------------------------------------------------------------------------
# Public entry points
# --------------------------------------------------------------------------------------------


async def execute_flow(
    flow: Flow,
    state: State,
    *,
    budget_policy: BudgetPolicy | None = None,
    config: RunConfig | None = None,
) -> FlowResult:
    """Run a flow to completion and return its result (drains the engine)."""
    run = _FlowRun(flow, state, budget_policy=budget_policy, config=config)
    events = run.events()
    try:
        async for _ in events:
            pass
    finally:
        await events.aclose()
    if run.result is None:  # pragma: no cover - the engine always sets it before finishing
        raise RuntimeError(f"flow {flow.name!r} finished without a result")
    return run.result


def execute_flow_sync(
    flow: Flow,
    state: State,
    *,
    budget_policy: BudgetPolicy | None = None,
    config: RunConfig | None = None,
) -> FlowResult:
    """Sync wrapper around :func:`execute_flow`."""
    return _run_sync(execute_flow(flow, state, budget_policy=budget_policy, config=config))


def iter_flow(
    flow: Flow,
    state: State,
    *,
    budget_policy: BudgetPolicy | None = None,
    config: RunConfig | None = None,
) -> FlowExecution:
    """Start iterating a flow run: events as they happen, then ``.result``.

    The LLM calls its steps make stream, as ``llm_event``s (D54).
    """
    run = _FlowRun(flow, state, budget_policy=budget_policy, config=config, tokens=True)
    return FlowExecution(run)


class FlowExecution:
    """A flow run being iterated: an async iterator of :class:`FlowEvent`, then its result.

    Nothing runs until the first event is requested, and the run only moves past a step when the
    next event is requested. ``result`` is ``None`` until the run has finished.

    A ``break`` does not stop the run by itself: the steps in flight keep running while the
    execution is referenced. :meth:`aclose`, or leaving an ``async with`` block, cancels them and
    closes the run's meter; so does garbage collection once nothing references the execution.
    """

    __slots__ = ("_events", "_run")

    def __init__(self, run: _FlowRun) -> None:
        self._run = run
        self._events = run.events()

    def __aiter__(self) -> FlowExecution:
        return self

    async def __anext__(self) -> FlowEvent:
        return await self._events.__anext__()

    async def aclose(self) -> None:
        """Stop the run: cancel the steps still running and close its meter."""
        await self._events.aclose()

    async def __aenter__(self) -> FlowExecution:
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.aclose()

    @property
    def result(self) -> FlowResult | None:
        """The finished run's result, or ``None`` while it is running or if it was abandoned."""
        return self._run.result

    @property
    def state(self) -> State:
        """The state the run reads and writes."""
        return self._run.state

    @property
    def meter_scope(self) -> MeterScope | None:
        """The run's meter scope, once the run has started."""
        return self._run.scope


class SyncFlowExecution:
    """Synchronous counterpart of :class:`FlowExecution`; the run happens on a background loop.

    As with the async execution, a ``break`` leaves the run going on its thread while the object
    is referenced; :meth:`close`, or leaving a ``with`` block, cancels it, and so does letting the
    object go, as ``for event in flow.iter_sync(state)`` does.

    The thread runs ahead of the consumer by up to the bridge's buffer of events (256), then waits
    for it, so the run can be over while its last events still wait to be read, and a run left
    unread stops there until it is read or closed. ``result`` follows what the consumer has
    received, as with the async execution: it shows with the run's ``flow_end``.
    """

    __slots__ = ("_ended", "_events", "_execution")

    def __init__(self, start: Callable[[], FlowExecution]) -> None:
        # The run's thread holds the execution, never ``self``: were it to, an execution nobody
        # else holds would never be let go, and its run never stopped.
        execution = start()
        self._execution = execution
        self._ended = False
        self._events: Iterator[FlowEvent] = _stream_sync(lambda: execution)

    def __iter__(self) -> SyncFlowExecution:
        return self

    def __next__(self) -> FlowEvent:
        event = next(self._events)
        # A nested flow runs as a step (``run()``), so the one ``flow_end`` here is this run's.
        if event.type == "flow_end":
            self._ended = True
        return event

    def close(self) -> None:
        """Stop consuming; the background run is cancelled."""
        close = getattr(self._events, "close", None)
        if callable(close):
            close()

    def __enter__(self) -> SyncFlowExecution:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    @property
    def result(self) -> FlowResult | None:
        """The finished run's result once its ``flow_end`` has been received, else ``None``."""
        return self._execution.result if self._ended else None


# --------------------------------------------------------------------------------------------
# Engine
# --------------------------------------------------------------------------------------------


class _FlowTimeout(Exception):
    """Internal signal that this run's own ``timeout`` elapsed; never escapes the run."""


class _OrchestrationError(Exception):
    """A user-supplied ``when`` or ``Scope`` callable raised while scheduling a step."""

    def __init__(self, kind: str, error: Exception) -> None:
        super().__init__(f"{kind} error: {type(error).__name__}: {error}")


class _FlowRun:
    """One run of a flow: the bookkeeping behind the engine generator."""

    __slots__ = (
        "_events",
        "_metered",
        "_running",
        "_signal",
        "_started",
        "budget_policy",
        "config",
        "deadline",
        "denied_by",
        "failed_step",
        "final_step",
        "flow",
        "owned",
        "result",
        "results",
        "scope",
        "span_id",
        "state",
        "tokens",
        "traces",
    )

    def __init__(
        self,
        flow: Flow,
        state: State,
        *,
        budget_policy: BudgetPolicy | None,
        config: RunConfig | None,
        tokens: bool = False,
    ) -> None:
        self.flow = flow
        self.state = state
        self.budget_policy = budget_policy
        self.config = config
        self.tokens = tokens
        # The steps announced with a step_start and not yet ended, with when they started.
        self._started: dict[str, float] = {}
        # What the meter measured in each step whose span has closed: a cut step's trace reads it.
        self._metered: dict[str, MeterSnapshot] = {}
        self.traces: list[StepTrace] = []
        self.results: dict[str, Result] = {}
        self.result: FlowResult | None = None
        self.scope: MeterScope | None = None
        self.owned = False
        self.span_id: str | None = None
        self.deadline: float | None = None
        self.denied_by: str | None = None  # the cap whose refusal stopped the run
        # How a DAG run that reached its end went (``_Graph.last_step`` and ``unhandled``).
        self.final_step: str | None = None
        self.failed_step: str | None = None
        # What the consumer has not heard yet. A step's LLM calls in other threads append to it
        # too (``_llm_events``); a deque's append and popleft are atomic.
        self._events: deque[FlowEvent] = deque()
        self._signal: asyncio.Event | None = None
        self._running: dict[_StepTask, str] = {}

    # ---------------------------------------------------------------------------- lifecycle

    async def events(self) -> AsyncGenerator[FlowEvent]:
        """The engine: yields the run's events and records its result before ``flow_end``."""
        flow = self.flow
        started = time.monotonic()
        capture = flow.trace_capture
        initial_state = {} if capture == "none" else copy_state(self.state.to_dict())
        parent_children = _child_traces.get()
        scope, self.owned = _open_meter_scope(flow, self.budget_policy, self.config)
        self.scope = scope
        # A nested run shares its owner's scope, in a span of its own under the one current where
        # it starts (the parent step's): the step sees the nested spend, and the run's entry in
        # the step's trace carries its own.
        self.span_id = None if self.owned else scope.open_span("flow", current_span_id())
        metered: MeterSnapshot | None = None
        self._signal = asyncio.Event()
        if flow.timeout is not None:
            self.deadline = asyncio.get_running_loop().time() + flow.timeout

        body = self._run_dag() if flow.is_dag else self._run_sequential()
        stopping = self._stopping(body)
        try:
            yield FlowEvent(type="flow_start", flow_name=flow.name)
            async for event in stopping:
                yield event
        finally:
            # Also runs when the consumer abandons the iteration (GeneratorExit/cancellation):
            # no step keeps running and no started meter operation leaks past the run.
            try:
                await stopping.aclose()
                await body.aclose()
                await self._cancel_running()
            finally:
                metered = (
                    self._close_meter()
                )  # even if a second cancellation interrupts the cleanup

        trace = Trace(
            flow_name=flow.name,
            steps=tuple(self.traces),
            initial_state=initial_state,
            duration=time.monotonic() - started,
            metadata=_trace_metadata(scope, self.denied_by),
        )
        self.result = FlowResult(
            state=self.state,
            trace=trace,
            results=self.results,
            meter_scope=scope,
            denied_by=self.denied_by,
            final_step=self.final_step,
            failed_step=self.failed_step,
        )
        if parent_children is not None:
            parent_children.append(
                StepTrace(
                    name=flow.name,
                    duration=trace.duration,
                    error=self.result.error,
                    metered=metered,
                    children=trace.steps,
                    started_at=started,
                )
            )
        yield FlowEvent(type="flow_end", flow_name=flow.name, trace=trace)

    def _close_meter(self) -> MeterSnapshot:
        """What the run's meter measured; then the scope closes (a run that owns it) or the run's
        own span does (a nested run)."""
        scope = self.scope
        assert scope is not None
        if self.owned:
            metered = scope.snapshot()
            scope.close()
        else:
            assert self.span_id is not None
            metered = scope.for_span(self.span_id)
            scope.close_span(self.span_id)
        return metered

    async def _stopping(self, body: AsyncGenerator[FlowEvent]) -> AsyncGenerator[FlowEvent]:
        """The body's events, then how the run stopped, if it stopped early: a budget denial,
        the flow's timeout, or a bug leaving the engine. Every step still running ends first."""
        flow = self.flow
        try:
            async for event in body:
                yield event
        except AdmissionDenied as exc:
            if not self.owned:
                raise  # nested run: the owning (outermost) run converts it once, at the top
            self.denied_by = exc.dimension
            _append_denial(exc, self.traces, self.results, flow.trace_capture)
            yield FlowEvent(
                type="policy_decision", flow_name=flow.name, policy_decision="budget_exceeded"
            )
        except _FlowTimeout:
            message = self._timeout_message()
            await self._cancel_running()  # stopped before the consumer hears of the timeout
            for event in self._queued():
                yield event
            for event in self._cut_all(f"cut by the flow's timeout: {message}", "timeout"):
                yield event
            self._record_timeout(message)
            yield FlowEvent(type="timeout", flow_name=flow.name, error=message)
        except Exception as exc:
            await self._cancel_running()
            for event in self._queued():
                yield event
            for event in self._cut_all(f"the flow stopped: {type(exc).__name__}: {exc}", "halt"):
                yield event
            raise

    def _queued(self) -> list[FlowEvent]:
        """The events the steps emitted that no one has heard yet (a ``step_start``, a step's
        ``llm_event``s): they come before the ends of the steps the run cuts."""
        queued = list(self._events)
        self._events.clear()
        return queued

    async def _cancel_running(self) -> None:
        running = [task for task in self._running if not task.done()]
        for task in running:
            task.cancel()
        if running:
            await asyncio.gather(*running, return_exceptions=True)

    # ---------------------------------------------------------------------------- modes

    async def _run_sequential(self) -> AsyncGenerator[FlowEvent]:
        """Each step is a wave of one; a cyclic flow repeats its steps while any of them runs."""
        flow = self.flow
        cyclic = any(fs.when is not None for fs in flow.steps)
        limit = flow.max_iterations if cyclic else None
        passes = 0
        while limit is None or passes < limit:
            ran = False
            for fs in flow.steps:
                wave = _Wave([fs])
                async for event in self._run_wave(wave):
                    yield event
                if wave.stopped or any(self._halts(fs, result) for _, fs, result in wave.finished):
                    return
                ran = ran or bool(wave.finished)
            if not cyclic or not ran:
                return
            passes += 1

    async def _run_dag(self) -> AsyncGenerator[FlowEvent]:
        """Each set of steps whose dependencies have ended runs as one wave."""
        graph = _Graph(self.flow)
        while ready := graph.ready():
            wave = _Wave([])
            for fs in ready:
                blocked = _blocked_by(fs, graph.failed, graph.skipped)
                if not blocked:
                    wave.steps.append(fs)
                    continue
                graph.skip(fs)
                yield self._record_skip(fs, _skip_reason(fs, blocked), blocked)
            if not wave.steps:
                continue
            async for event in self._run_wave(wave):
                yield event
            if wave.stopped:
                return
            graph.settle(wave)
        self.final_step, self.failed_step = graph.last_step(), graph.unhandled()

    async def _run_wave(self, wave: _Wave) -> AsyncGenerator[FlowEvent]:
        """Launch a wave's steps together; ``wave.stopped`` when the run must end after it.

        Every check that can stop a run between steps lives here: the wall-time budget before and
        after the wave, the run's deadline, and each step's ``Scope`` and ``when``.
        """
        if (stop := self._over_budget()) is not None:
            wave.stopped = True
            yield stop
            return
        self._check_deadline()
        snapshot = self.state.snapshot()
        launches: list[tuple[FlowStep, StateSnapshot]] = []
        for fs in wave.steps:
            try:
                scoped = self._prepare(fs, snapshot)
            except _OrchestrationError as error:
                wave.stopped = True
                for event in self._record_orchestration_error(fs, error):
                    yield event
                return
            if scoped is None:
                wave.skipped.append(fs)
                yield self._record_skip(fs, "condition not met")
            else:
                launches.append((fs, scoped))
        if launches:
            async for event in self._launch(wave, launches):
                yield event
            if (stop := self._over_budget()) is not None:
                wave.stopped = True
                yield stop

    async def _launch(
        self, wave: _Wave, launches: list[tuple[FlowStep, StateSnapshot]]
    ) -> AsyncGenerator[FlowEvent]:
        """Run the steps, each announcing its end as it finishes; the last one merges the wave.

        A budget denial is terminal, but only once the siblings have finished and been kept; a
        timeout keeps the siblings that finished before it.
        """
        limit = self.flow.max_parallelism
        semaphore = asyncio.Semaphore(limit) if limit is not None else None
        tasks = {
            self._spawn(fs, scoped, semaphore): (index, fs)
            for index, (fs, scoped) in enumerate(launches)
        }
        wave.pending = len(tasks)

        def settle(task: _StepTask) -> list[FlowEvent]:
            return self._settle(wave, task, *tasks[task])

        try:
            async for event in self._wait(list(tasks), settle):
                yield event
        except _FlowTimeout:
            self._merge(wave)
            raise
        if wave.denial is not None:
            raise wave.denial

    def _settle(self, wave: _Wave, task: _StepTask, index: int, fs: FlowStep) -> list[FlowEvent]:
        """A step that finished: its end recorded, and the wave merged if it was the last."""
        wave.pending -= 1
        error = task.exception()
        events: list[FlowEvent] = []
        if isinstance(error, AdmissionDenied):
            wave.denial = wave.denial or error
            events.append(
                self._cut(fs.step.name, f"stopped by the budget: {error}", "budget_exceeded")
            )
        elif error is not None:
            raise error
        else:
            result, trace = task.result()
            wave.finished.append((index, fs, result))
            events.append(self._ended(fs.step.name, result, trace))
        if wave.pending == 0:
            self._merge(wave)
        return events

    def _merge(self, wave: _Wave) -> None:
        """Fold the wave's finished results into the state once, in launch order."""
        if wave.merged:
            return
        wave.merged = True
        finished = [result for _, _, result in sorted(wave.finished, key=lambda item: item[0])]
        if finished:
            self.state.merge(*finished)

    # ---------------------------------------------------------------------------- steps

    def _spawn(
        self, fs: FlowStep, scoped: StateSnapshot, semaphore: asyncio.Semaphore | None
    ) -> _StepTask:
        task = asyncio.create_task(self._step(fs, scoped, semaphore))
        self._running[task] = fs.step.name
        task.add_done_callback(self._forget)
        return task

    def _forget(self, task: _StepTask) -> None:
        self._running.pop(task, None)

    async def _step(
        self, fs: FlowStep, scoped: StateSnapshot, semaphore: asyncio.Semaphore | None
    ) -> tuple[Result, StepTrace]:
        if semaphore is None:
            return await self._execute(fs, scoped)
        async with semaphore:
            return await self._execute(fs, scoped)

    async def _execute(self, fs: FlowStep, scoped: StateSnapshot) -> tuple[Result, StepTrace]:
        flow_name = self.flow.name
        name = fs.step.name
        self._started[name] = time.monotonic()
        self._emit(FlowEvent(type="step_start", flow_name=flow_name, step_name=name))

        def on_decision(decision: PolicyDecision) -> None:
            self._emit(_decision_event(flow_name, name, decision))

        children: list[StepTrace] = []
        token = _child_traces.set(children)
        try:
            with bind_meter(self.scope, self.span_id), self._llm_events(name):
                result, trace = await execute_step(
                    fs.step,
                    scoped,
                    policy=self.flow.policy,
                    on_decision=on_decision,
                    capture=self.flow.trace_capture,
                    on_metered=functools.partial(self._metered.__setitem__, name),
                )
        finally:
            _child_traces.reset(token)
        if children:
            trace = replace(trace, children=_link_children(name, children))
        return result, trace

    @contextlib.contextmanager
    def _llm_events(self, name: str) -> Iterator[None]:
        """In an iterated run, the step's LLM calls stream into its events (D54).

        A run that is not iterated binds nothing, so a nested ``run()`` keeps the channel of the
        step it runs in, and its calls show under that step. A call the step leaves running (a
        tool's thread the executor stopped waiting for, a task nobody awaits) keeps the channel
        but is heard no more once the step has ended, and never fails because the run's loop has
        closed.

        An event is the step's when its call hands it over before the step ends: the sink queues
        it in the caller's thread, under the lock the step's end takes, and only the consumer's
        wake-up goes through the loop. A step can have a thread's answer before the loop runs
        what that thread scheduled on it (a ``complete_sync`` that blocks the loop's thread, or
        an ``asyncio.to_thread`` whose thread finished before it was awaited, which CPython
        3.13.12+ resolves without a loop turn), so queueing the event on the loop would lose it.
        """
        if not self.tokens:
            yield
            return
        loop = asyncio.get_running_loop()
        flow_name = self.flow.name
        ending = threading.Lock()
        live = True

        def sink(event: StreamEvent, call: str) -> None:
            with ending:
                if not live:
                    return
                self._events.append(
                    FlowEvent(
                        type="llm_event",
                        flow_name=flow_name,
                        step_name=name,
                        llm_event=event,
                        llm_call=call,
                    )
                )
            self._wake(loop)

        with llm_events_to(sink):
            try:
                yield
            finally:
                with ending:
                    live = False

    def _wake(self, loop: asyncio.AbstractEventLoop) -> None:
        """Wake the run's consumer, waiting on ``loop``, from any thread: an event is queued."""
        signal = self._signal
        if signal is None:
            return
        if _running_loop() is loop:
            signal.set()
            return
        # A call made in another thread (a sync tool's ``complete_sync``).
        with contextlib.suppress(RuntimeError):  # the run's loop has closed: nobody listens
            loop.call_soon_threadsafe(signal.set)

    def _emit(self, event: FlowEvent) -> None:
        self._events.append(event)
        if self._signal is not None:
            self._signal.set()

    async def _wait(
        self, tasks: list[_StepTask], settle: Callable[[_StepTask], list[FlowEvent]]
    ) -> AsyncGenerator[FlowEvent]:
        """Yield the steps' events as they arrive, and each step's end as it finishes.

        Within the run's deadline: a steady stream of events never postpones it.
        """
        signal = self._signal
        assert signal is not None
        loop = asyncio.get_running_loop()
        pending = list(tasks)
        while True:
            while self._events:
                yield self._events.popleft()
            finished = [task for task in pending if task.done()]
            if finished:
                for task in finished:
                    pending.remove(task)
                    for event in settle(task):
                        yield event
                continue  # other steps ran while those were consumed: drain again before waiting
            if not pending:
                return
            if self.deadline is not None and loop.time() >= self.deadline:
                raise _FlowTimeout
            signal.clear()  # no await since the drain above, so no event can slip past
            timeout = None if self.deadline is None else max(0.0, self.deadline - loop.time())
            waiter = asyncio.ensure_future(signal.wait())
            try:
                done, _ = await asyncio.wait(
                    {*pending, waiter}, timeout=timeout, return_when=asyncio.FIRST_COMPLETED
                )
            finally:
                waiter.cancel()
            if not done:
                raise _FlowTimeout

    # ---------------------------------------------------------------------------- bookkeeping

    def _prepare(self, fs: FlowStep, snapshot: StateSnapshot) -> StateSnapshot | None:
        """The step's scoped snapshot, or ``None`` when its ``when`` says not to run it.

        Under the run's meter, as a step is: a ``Scope`` that calls a model to shorten a value
        spends the run's budget.
        """
        with bind_meter(self.scope, self.span_id):
            scoped = self._scoped(fs, snapshot)
            if fs.when is not None and not self._condition(fs, scoped):
                return None
            return scoped

    def _scoped(self, fs: FlowStep, snapshot: StateSnapshot) -> StateSnapshot:
        scope = fs.scope or fs.step.scope or self.flow.scope
        try:
            return apply_scope(snapshot, scope)
        except AdmissionDenied:
            raise  # the budget's denial of a call the scope made: it ends the run as in a step
        except Exception as exc:
            raise _OrchestrationError("scope", exc) from exc

    def _condition(self, fs: FlowStep, scoped: StateSnapshot) -> bool:
        assert fs.when is not None
        try:
            return bool(fs.when(scoped))
        except AdmissionDenied:
            raise
        except Exception as exc:
            raise _OrchestrationError("condition", exc) from exc

    def _ended(self, name: str, result: Result, trace: StepTrace) -> FlowEvent:
        """Record how a step ended and announce it: the one place a ``step_end`` is made."""
        self._started.pop(name, None)
        self._metered.pop(name, None)
        self.traces.append(trace)
        self.results[name] = result
        return FlowEvent(
            type="step_end",
            flow_name=self.flow.name,
            step_name=name,
            result=result,
            error=result.error,
            step_trace=trace,
        )

    def _cut(self, name: str, reason: str, decision: PolicyDecision) -> FlowEvent:
        """End a started step the run cut short: its trace says why and how long it ran."""
        now = time.monotonic()
        started = self._started.get(name, now)
        result = Result(error=reason)
        output_result, output_keys = capture_result(result.to_dict(), self.flow.trace_capture)
        trace = StepTrace(
            name=name,
            output_result=output_result,
            output_keys=output_keys,
            duration=now - started,
            metered=self._metered.get(name),
            error=reason,
            policy_decisions=(decision,),
            started_at=started,
        )
        return self._ended(name, result, trace)

    def _cut_all(self, reason: str, decision: PolicyDecision) -> list[FlowEvent]:
        """End every step still running, in the order they started."""
        names = sorted(self._started, key=self._started.__getitem__)
        return [self._cut(name, reason, decision) for name in names]

    def _record_skip(
        self, fs: FlowStep, reason: str, blocked_by: dict[str, DependencyOutcome] | None = None
    ) -> FlowEvent:
        trace = StepTrace(
            name=fs.step.name,
            skipped=True,
            skip_reason=reason,
            blocked_by=blocked_by or {},
            started_at=time.monotonic(),
        )
        self.traces.append(trace)
        return FlowEvent(
            type="step_skipped",
            flow_name=self.flow.name,
            step_name=fs.step.name,
            step_trace=trace,
        )

    def _record_orchestration_error(
        self, fs: FlowStep, error: _OrchestrationError
    ) -> tuple[FlowEvent, FlowEvent]:
        """A raising ``when``/``Scope`` callable is a programming error: record it and halt."""
        name = fs.step.name
        message = f"{error} (step {name!r})"
        result = Result(error=message)
        output_result, output_keys = capture_result(result.to_dict(), self.flow.trace_capture)
        trace = StepTrace(
            name=name,
            output_result=output_result,
            output_keys=output_keys,
            error=message,
            policy_decisions=("halt",),
            started_at=time.monotonic(),
        )
        start = FlowEvent(type="step_start", flow_name=self.flow.name, step_name=name)
        return start, self._ended(name, result, trace)

    def _timeout_message(self) -> str:
        in_flight = sorted(name for task, name in self._running.items() if not task.done())
        suffix = f" (in flight: {', '.join(in_flight)})" if in_flight else ""
        return f"Flow {self.flow.name!r} timed out after {self.flow.timeout}s{suffix}"

    def _record_timeout(self, message: str) -> None:
        result = Result(error=message)
        self.results["flow_timeout"] = result
        output_result, output_keys = capture_result(result.to_dict(), self.flow.trace_capture)
        self.traces.append(
            StepTrace(
                name="flow_timeout",
                output_result=output_result,
                output_keys=output_keys,
                error=message,
                policy_decisions=("timeout",),
                started_at=time.monotonic(),
            )
        )

    def _halts(self, fs: FlowStep, result: Result) -> bool:
        """Whether a sequential flow stops here: an error, under a policy that halts on it."""
        policy = fs.step.policy or self.flow.policy
        return result.is_error and (policy is None or policy.on_exhausted == "halt")

    def _check_deadline(self) -> None:
        if self.deadline is not None and asyncio.get_running_loop().time() >= self.deadline:
            raise _FlowTimeout

    def _over_budget(self) -> FlowEvent | None:
        """Record and report a breached wall-time budget (the one cap checked between steps)."""
        report = _wall_time_breach(self.scope)
        if report is None:
            return None
        dimension = report.breached[0] if report.breached else "budget"
        _append_budget_exceeded_trace(
            f"Budget exceeded: {dimension}",
            report.to_dict(),
            self.traces,
            self.results,
            self.flow.trace_capture,
        )
        return FlowEvent(
            type="policy_decision", flow_name=self.flow.name, policy_decision="budget_exceeded"
        )


# --------------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------------


def _decision_event(flow_name: str, step_name: str, decision: PolicyDecision) -> FlowEvent:
    """Stream a policy decision the moment the step engine takes it."""
    if decision == "retry":
        return FlowEvent(
            type="retry", flow_name=flow_name, step_name=step_name, policy_decision=decision
        )
    if decision == "fallback":
        return FlowEvent(
            type="fallback", flow_name=flow_name, step_name=step_name, policy_decision=decision
        )
    if decision == "timeout":
        return FlowEvent(
            type="timeout", flow_name=flow_name, step_name=step_name, policy_decision=decision
        )
    return FlowEvent(
        type="policy_decision", flow_name=flow_name, step_name=step_name, policy_decision=decision
    )


def _link_children(step_name: str, children: list[StepTrace]) -> tuple[StepTrace, ...]:
    """The traces of flows run inside a step, as that step's children.

    A step made by ``Flow.as_step()`` runs exactly one nested flow of the same name; its steps are
    linked directly rather than nesting the flow under a step of the same name.
    """
    if len(children) == 1 and children[0].name == step_name:
        return children[0].children
    return tuple(children)


class _Wave:
    """Steps launched together: sequential mode's one step, or a DAG's ready set."""

    __slots__ = ("denial", "finished", "merged", "pending", "skipped", "steps", "stopped")

    def __init__(self, steps: list[FlowStep]) -> None:
        self.steps = steps
        self.finished: list[tuple[int, FlowStep, Result]] = []  # launch index, step, result
        self.skipped: list[FlowStep] = []
        self.denial: AdmissionDenied | None = None
        self.pending = 0
        self.merged = False
        self.stopped = False


class _Graph:
    """A DAG flow's schedule: what each step waits for, and how each one ended."""

    __slots__ = ("completed", "dependents", "failed", "may_fail", "skipped", "steps", "waiting")

    def __init__(self, flow: Flow) -> None:
        self.steps = {fs.step.name: fs for fs in flow.steps}
        self.waiting = {fs.step.name: len(fs.dependencies) for fs in flow.steps}
        self.may_fail = {
            name
            for name, fs in self.steps.items()
            if (policy := fs.step.policy or flow.policy) and policy.on_exhausted == "continue"
        }
        self.dependents: dict[str, list[str]] = {name: [] for name in self.steps}
        for fs in flow.steps:
            for dep in fs.dependencies:
                self.dependents[dep].append(fs.step.name)
        self.completed: set[str] = set()
        self.failed: set[str] = set()
        self.skipped: set[str] = set()

    def ready(self) -> list[FlowStep]:
        """The steps not yet run whose dependencies have all ended."""
        ended = self.completed | self.failed | self.skipped
        return [
            self.steps[name]
            for name, waiting in self.waiting.items()
            if waiting == 0 and name not in ended
        ]

    def skip(self, fs: FlowStep) -> None:
        self.skipped.add(fs.step.name)
        self._release(fs.step.name)

    def settle(self, wave: _Wave) -> None:
        """Record how the wave's steps ended and release their dependents."""
        for _, fs, result in wave.finished:
            (self.failed if result.is_error else self.completed).add(fs.step.name)
            self._release(fs.step.name)
        for fs in wave.skipped:
            self.skip(fs)

    def last_step(self) -> str | None:
        """The last declared of the steps that ran and that no other step that ran waited for."""
        ran = self.completed | self.failed
        ends = [name for name in self.steps if name in ran and not self._ran_after(name)]
        return ends[-1] if ends else None

    def unhandled(self) -> str | None:
        """The first declared step that failed with no step running after it.

        A step runs after a failed one only when it says so (``after_any``, ``after_optional``),
        so it takes care of the failure. A step whose policy lets the run go on
        (``on_exhausted="continue"``) needs none.
        """
        failed = (name for name in self.steps if name in self.failed and name not in self.may_fail)
        return next((name for name in failed if not self._ran_after(name)), None)

    def _ran_after(self, name: str) -> bool:
        ran = self.completed | self.failed
        return any(dependent in ran for dependent in self.dependents[name])

    def _release(self, name: str) -> None:
        for dependent in self.dependents[name]:
            self.waiting[dependent] -= 1


_ENDED: dict[DependencyOutcome, str] = {"failed": "failed", "skipped": "was skipped"}


def _blocked_by(fs: FlowStep, failed: set[str], skipped: set[str]) -> dict[str, DependencyOutcome]:
    """The dependencies that keep a step whose dependencies have all ended from running, each with
    how it ended: every ``after`` one that did not succeed, and the ``after_any`` ones when none
    of them did. ``after_optional`` ones never block. Empty when the step runs."""

    def unsucceeded(names: tuple[str, ...]) -> dict[str, DependencyOutcome]:
        found: dict[str, DependencyOutcome] = {}
        for name in names:
            if name in failed:
                found[name] = "failed"
            elif name in skipped:
                found[name] = "skipped"
        return found

    blocked = unsucceeded(fs.after)
    either = unsucceeded(fs.after_any)
    if fs.after_any and len(either) == len(fs.after_any):
        blocked.update(either)
    return blocked


def _skip_reason(fs: FlowStep, blocked: dict[str, DependencyOutcome]) -> str:
    """``blocked`` in words: the ``after`` dependencies, then the ``after_any`` ones."""
    required = [f"{name!r} {_ENDED[blocked[name]]}" for name in fs.after if name in blocked]
    either = [f"{name!r} {_ENDED[blocked[name]]}" for name in fs.after_any if name in blocked]
    parts = []
    if required:
        parts.append(
            ("dependency " if len(required) == 1 else "dependencies ") + ", ".join(required)
        )
    if either:
        parts.append("no dependency in after_any succeeded: " + ", ".join(either))
    return "; ".join(parts)


def _open_meter_scope(
    flow: Flow,
    override: BudgetPolicy | None = None,
    config: RunConfig | None = None,
) -> tuple[MeterScope, bool]:
    """The run's meter scope, inheriting an enclosing one so nested flows share one budget.

    Returns ``(scope, owned)``; only the outermost run that created the scope closes it. A per-run
    ``config`` (full :class:`RunConfig`) takes precedence over a per-run ``override`` budget, which
    takes precedence over the construction-time ``budget_policy``; all are ignored when a scope is
    inherited. The scope lives on the run (and on its :class:`FlowResult`), never in the ``State``.
    """
    inherited = current_meter()
    if inherited is not None:
        return inherited, False
    if config is not None:
        return MeterScope(config), True
    policy = override if override is not None else flow.budget_policy
    controller = BudgetController(policy) if policy is not None and not policy.is_empty else None
    return MeterScope(RunConfig(controller=controller)), True


def _trace_metadata(scope: MeterScope | None, denied_by: str | None) -> dict[str, Any]:
    report = _scope_report(scope, denied_by)
    return {"meter": report.to_dict()} if report is not None else {}


def _wall_time_breach(scope: MeterScope | None) -> BudgetReport | None:
    """Report if the run exceeded WALL-TIME — the one cap not enforced at a charge site.

    Call/token/cost caps are checked at the charge site: the controller denies the call that comes
    after a cap was passed (the one that would pass it, with ``reserve="strict"``), and that
    surfaces as an :class:`AdmissionDenied` caught at the top.
    """
    if scope is None or not isinstance(scope.controller, BudgetController):
        return None
    policy = scope.controller.policy
    if policy.max_wall_s is None:
        return None
    snap = scope.snapshot()
    if snap.elapsed_s <= policy.max_wall_s:
        return None
    return BudgetReport.from_snapshot(snap, policy)


def _append_denial(
    exc: AdmissionDenied,
    traces: list[StepTrace],
    results: dict[str, Result],
    capture: TraceCapture,
) -> None:
    """Record a hard mid-step admission denial (raised at a charge site) as budget_exceeded."""
    info = {
        "dimension": exc.dimension,
        "limit": exc.limit,
        "current": exc.current,
        "attempted": exc.attempted,
    }
    _append_budget_exceeded_trace(str(exc), info, traces, results, capture)


def _append_budget_exceeded_trace(
    message: str,
    info: dict[str, Any],
    traces: list[StepTrace],
    results: dict[str, Result],
    capture: TraceCapture,
) -> None:
    result = Result(error=message, artifacts={"budget_exceeded": info})
    results["budget_exceeded"] = result
    output_result, output_keys = capture_result(result.to_dict(), capture)
    traces.append(
        StepTrace(
            name="budget_exceeded",
            output_result=output_result,
            output_keys=output_keys,
            error=message,
            policy_decisions=("budget_exceeded",),
            started_at=time.monotonic(),
        )
    )


def _running_loop() -> asyncio.AbstractEventLoop | None:
    try:
        return asyncio.get_running_loop()
    except RuntimeError:
        return None
