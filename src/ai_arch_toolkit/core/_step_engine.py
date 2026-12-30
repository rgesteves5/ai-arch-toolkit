"""Step execution engine — single-step execution with policy enforcement."""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import logging
import random
import time
from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import Any

from ai_arch_toolkit.core._exceptions import error_text
from ai_arch_toolkit.core._metering._admission import AdmissionDenied, MeterSnapshot
from ai_arch_toolkit.core._metering._money import Money
from ai_arch_toolkit.core._metering._scope import current_meter, open_span
from ai_arch_toolkit.core._policy import Policy
from ai_arch_toolkit.core._state import StateSnapshot
from ai_arch_toolkit.core._step import Result, Step
from ai_arch_toolkit.core._sync import _run_sync
from ai_arch_toolkit.core._trace import (
    PolicyDecision,
    StepTrace,
    TraceCapture,
    capture_result,
    capture_state,
)

logger = logging.getLogger(__name__)


async def execute_step(
    step: Step,
    snapshot: StateSnapshot,
    *,
    policy: Policy | None = None,
    on_decision: Callable[[PolicyDecision], None] | None = None,
    capture: TraceCapture = "keys",
    on_metered: Callable[[MeterSnapshot], None] | None = None,
) -> tuple[Result, StepTrace]:
    """Execute a single Step against a (possibly scoped) snapshot.

    The caller is responsible for applying any Scope before calling this.
    Returns the Result and a StepTrace recording what happened.

    Args:
        step: The step to run.
        snapshot: The (already scoped) state the step reads.
        policy: Default policy for a step that declares none — a Flow passes its own policy
            here. The step's own ``policy`` always wins.
        on_decision: Called with each policy decision the moment it is taken (retry, timeout,
            fallback, ...), so a caller can stream it; the trace records the same decisions.
        capture: What the trace records of the snapshot and the result — key names
            (``"keys"``), deep copies (``"full"``), or neither (``"none"``). The input is
            recorded before the step runs, so the step cannot rewrite it.
        on_metered: Called with what the meter measured in the step when its span closes, also
            when the step is cancelled or raises, so a caller that cuts it short can record
            what it spent. Never called without a meter.
    """
    policy = step.policy or policy or Policy()
    input_state, input_keys = capture_state(snapshot.to_dict(), capture)
    t0 = time.monotonic()
    decisions: list[PolicyDecision] = []

    def record(decision: PolicyDecision) -> None:
        decisions.append(decision)
        if on_decision is not None:
            on_decision(decision)

    # Under a meter, the step runs in a span of its own (the span contextvar isolates it across
    # concurrent DAG steps): the trace records the step's OWN metered spend, read before the span
    # closes, and a per-step ``max_cost`` projects the same span, not the run's total.
    meter = current_meter()
    metered: MeterSnapshot | None = None
    with open_span("step") as span_id:
        try:
            result, attempts = await _run_attempts(step, snapshot, policy, t0, record, span_id)
        finally:
            if meter is not None and span_id is not None:
                metered = meter.for_span(span_id)
                if on_metered is not None:
                    on_metered(metered)

    elapsed = time.monotonic() - t0
    output_result, output_keys = capture_result(result.to_dict(), capture)

    trace = StepTrace(
        name=step.name,
        input_state=input_state,
        output_result=output_result,
        input_keys=input_keys,
        output_keys=output_keys,
        duration=elapsed,
        cost=result.cost,
        confidence=result.confidence,
        usage=result.usage,
        metered=metered,
        attempts=attempts,
        policy_decisions=tuple(decisions),
        error=result.error,
        started_at=t0,
    )

    return result, trace


def execute_step_sync(
    step: Step,
    snapshot: StateSnapshot,
    *,
    policy: Policy | None = None,
    on_decision: Callable[[PolicyDecision], None] | None = None,
    capture: TraceCapture = "keys",
    on_metered: Callable[[MeterSnapshot], None] | None = None,
) -> tuple[Result, StepTrace]:
    """Sync wrapper around :func:`execute_step`."""
    return _run_sync(
        execute_step(
            step,
            snapshot,
            policy=policy,
            on_decision=on_decision,
            capture=capture,
            on_metered=on_metered,
        )
    )


async def _run_attempts(
    step: Step,
    snapshot: StateSnapshot,
    policy: Policy,
    t0: float,
    record: Callable[[PolicyDecision], None],
    span_id: str | None,
) -> tuple[Result, int]:
    """The retry/timeout/confidence/cost loop. ``span_id`` scopes this step's metered cost."""
    max_attempts = policy.retry.max_retries + 1
    declared: list[float] = []  # the cost each attempt so far wrote on its result
    for attempt in range(1, max_attempts + 1):
        retry_left = attempt < max_attempts
        result = await _attempt(step, snapshot, policy, t0)
        if result is None:  # timed out: never retried
            record("timeout")
            fallback = await _recovered(
                step, policy, snapshot, t0, record, policy.on_timeout, span_id, declared
            )
            return fallback or Result(
                error="Step timed out", duration=time.monotonic() - t0
            ), attempt
        declared.append(result.cost)
        if result.is_error:
            if retry_left:
                await _retry(attempt, policy, record)
                continue
            last = await _exhausted(result, step, policy, snapshot, t0, record, span_id, declared)
            return last, attempt
        if _low_confidence(result, policy):
            record("low_confidence")
            if policy.on_low_confidence == "retry" and retry_left:
                await _retry(attempt, policy, record)
                continue
            if policy.on_low_confidence == "escalate":
                record("escalate")
                return _within_cost(result, policy, span_id, declared, t0, record), attempt
            fallback = await _fallback(
                step, policy, snapshot, t0, record, policy.on_low_confidence
            )
            if fallback is not None:
                if fallback.is_error:
                    return fallback, attempt
                result = fallback
                declared.append(fallback.cost)
        return _within_cost(result, policy, span_id, declared, t0, record), attempt
    return Result(error="No result produced", duration=time.monotonic() - t0), max_attempts


async def _attempt(
    step: Step, snapshot: StateSnapshot, policy: Policy, t0: float
) -> Result | None:
    """One call of the step: its result, an error result if it raised, ``None`` if it timed out.

    Only the policy's own deadline is a step timeout. A ``TimeoutError`` that comes from inside
    the step (a provider's, a socket's) is an error like any other, so it is retried.
    """
    deadline = asyncio.timeout(policy.timeout)
    try:
        async with deadline:
            return await _call(step, snapshot)
    except AdmissionDenied:
        raise  # budget/admission denial is terminal — never retried, never an error Result
    except Exception as exc:
        if isinstance(exc, TimeoutError) and deadline.expired():
            return None
        return Result(error=error_text(exc), duration=time.monotonic() - t0)


async def _call(step: Step, snapshot: StateSnapshot) -> Result:
    """Run the step's function, and refuse by name one that is not a step's."""
    running: Any = step.fn(snapshot)
    if not inspect.isawaitable(running):
        raise TypeError(f"Step {step.name!r} is not async: declare its function with 'async def'")
    result: Any = await running
    if not isinstance(result, Result):
        returned = "None" if result is None else type(result).__name__
        raise TypeError(f"Step {step.name!r} returned {returned}, not a Result")
    return result


async def _retry(attempt: int, policy: Policy, record: Callable[[PolicyDecision], None]) -> None:
    record("retry")
    await asyncio.sleep(_compute_backoff(attempt - 1, policy))


async def _fallback(
    step: Step,
    policy: Policy,
    snapshot: StateSnapshot,
    t0: float,
    record: Callable[[PolicyDecision], None],
    strategy: str,
) -> Result | None:
    """The fallback's result when ``strategy`` says to fall back and there is one to run."""
    fallback = step.fallback or policy.fallback
    if strategy != "fallback" or fallback is None:
        return None
    record("fallback")
    return await _run_fallback(fallback, snapshot, t0, record)


async def _recovered(
    step: Step,
    policy: Policy,
    snapshot: StateSnapshot,
    t0: float,
    record: Callable[[PolicyDecision], None],
    strategy: str,
    span_id: str | None,
    declared: Sequence[float],
) -> Result | None:
    """The fallback's result after an error or a timeout, held to the step's ``max_cost`` by what
    the whole step is known to have spent (a failed call at its worst case).

    A failed fallback keeps its own error. A cost nobody can bound (a provider-hosted tool, a
    stream the failed attempt left open) is not held against the fallback's answer.
    """
    result = await _fallback(step, policy, snapshot, t0, record, strategy)
    if result is None or result.is_error:
        return result
    spent = [*declared, result.cost]
    return _within_cost(result, policy, span_id, spent, t0, record, known_only=True)


async def _exhausted(
    result: Result,
    step: Step,
    policy: Policy,
    snapshot: StateSnapshot,
    t0: float,
    record: Callable[[PolicyDecision], None],
    span_id: str | None,
    declared: Sequence[float],
) -> Result:
    """The last attempt failed: fall back, continue, or halt, as the policy says."""
    if policy.on_exhausted == "halt":
        record("halt")
        return result
    fallback = await _recovered(
        step, policy, snapshot, t0, record, policy.on_exhausted, span_id, declared
    )
    return fallback or result


def _low_confidence(result: Result, policy: Policy) -> bool:
    threshold = policy.confidence_threshold
    return (
        threshold is not None and result.confidence is not None and result.confidence < threshold
    )


def _within_cost(
    result: Result,
    policy: Policy,
    span_id: str | None,
    declared: Sequence[float],
    t0: float,
    record: Callable[[PolicyDecision], None],
    *,
    known_only: bool = False,
) -> Result:
    """``result``, or a cost error when what was spent for it passes ``max_cost``.

    What was spent is what the meter saw in the span plus every cost ``declared`` on a result: a
    declared cost is money the meter did not see, however its attempt ended (:class:`Result`).

    Fails CLOSED on a declared cost that is no amount, and, unless ``known_only``, when the span
    incurred an unbounded (unknown) cost: an unpriced model or a server tool cannot be bounded, so
    a ``max_cost`` step must not pass.
    """
    if policy.max_cost is None:
        return result
    spent, cost_unknown = _span_spend(span_id)
    detail = ""
    for cost in declared:
        amount = _amount(cost)
        if amount is None:
            detail = f"{cost!r} is not a cost (fail-closed)"
        else:
            spent += amount
    if cost_unknown and not known_only:
        detail = detail or "a call could not be priced (fail-closed)"
    if not detail and spent <= Money.from_usd(policy.max_cost):
        return result
    record("cost_exceeded")
    return Result(
        error=f"Cost exceeded limit {policy.max_cost}: {detail or f'cost {spent.to_float()}'}",
        cost=spent.to_float(),
        duration=time.monotonic() - t0,
    )


def _amount(cost: float) -> Money | None:
    """A declared cost as exact money, or ``None`` when it is none: not a number (``None`` for a
    model without a price, NaN), infinite, or negative, which would hide what the meter saw."""
    try:
        amount = Money.from_usd(cost)
    except (ArithmeticError, ValueError):
        return None
    return amount if amount >= Money.zero() else None


def _span_spend(span_id: str | None) -> tuple[Money, bool]:
    """Project this step's span: ``(bounded_cost, has_unbounded_cost)``.

    ``($0, False)`` when unmetered/uncapped. ``has_unbounded_cost`` flags unbounded spend,
    so the caller fails closed rather than treat it as $0: either a settled-but-unpriced call
    (unknown cost), or a metered op still IN FLIGHT when the step returned (e.g. a stream opened
    but never drained) — its cost isn't committed to the span yet, so the span total is unbounded.
    """
    meter = current_meter()
    if span_id is None or meter is None:
        return Money.zero(), False
    snap = meter.for_span(span_id)
    unbounded = snap.unknown_cost_count > 0 or meter.has_live_ops(span_id)
    return snap.cost + snap.uncertain_cost, unbounded


async def _run_fallback(
    step: Step, snapshot: StateSnapshot, t0: float, record: Callable[[PolicyDecision], None]
) -> Result:
    """Execute a fallback step, once, within the limits of its own policy: its ``timeout`` and
    its ``max_cost``, which counts what the fallback itself is known to have spent."""
    policy = step.policy or Policy()
    deadline = asyncio.timeout(policy.timeout)
    # A span of its own, to tell its spend from the step's, only when a limit asks for it.
    limited = policy.max_cost is not None
    try:
        with open_span("fallback") if limited else contextlib.nullcontext() as span_id:
            async with deadline:
                result = await _call(step, snapshot)
            if not result.is_error:
                spent = [result.cost]
                result = _within_cost(result, policy, span_id, spent, t0, record, known_only=True)
        return replace(result, duration=time.monotonic() - t0)
    except AdmissionDenied:
        raise  # terminal, even inside a fallback
    except Exception as exc:
        timed_out = isinstance(exc, TimeoutError) and deadline.expired()
        error = "Fallback timed out" if timed_out else f"Fallback failed: {error_text(exc)}"
        return Result(error=error, duration=time.monotonic() - t0)


def _compute_backoff(attempt: int, policy: Policy) -> float:
    """Exponential backoff with jitter."""
    config = policy.retry
    delay = config.base_delay * (2 ** min(attempt, 64))  # a larger exponent overflows a float
    jitter = random.uniform(0, delay * 0.25)
    return min(delay + jitter, config.max_delay)
