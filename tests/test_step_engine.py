"""Tests for the step execution engine."""

from __future__ import annotations

import asyncio
import math
from dataclasses import replace
from typing import Any, cast

import pytest

from ai_arch_toolkit.core._exceptions import ProviderTimeout
from ai_arch_toolkit.core._policy import Policy
from ai_arch_toolkit.core._retry import RetryConfig
from ai_arch_toolkit.core._state import StateSnapshot
from ai_arch_toolkit.core._step import Result, Step
from ai_arch_toolkit.core._step_engine import execute_step


class TestExecuteStep:
    async def test_simple_step(self) -> None:
        async def fn(snap: StateSnapshot) -> Result:
            return Result(value=snap["x"] + 1, artifacts={"y": 2})

        step = Step(name="add", fn=fn)
        data = {"current": {"x": 10}, "operational": {}, "persistent": {}, "world": {}}
        snap = StateSnapshot.from_dict(data)
        result, trace = await execute_step(step, snap)
        assert result.value == 11
        assert result.is_ok
        assert trace.name == "add"
        assert trace.attempts == 1

    async def test_step_error(self) -> None:
        async def fn(snap: StateSnapshot) -> Result:
            raise ValueError("boom")

        step = Step(name="fail", fn=fn)
        snap = StateSnapshot()
        result, trace = await execute_step(step, snap)
        assert result.is_error
        assert "boom" in result.error
        assert trace.error is not None

    async def test_retry_on_error(self) -> None:
        call_count = 0

        async def fn(snap: StateSnapshot) -> Result:
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                return Result(error="transient")
            return Result(value="ok")

        policy = Policy(retry=RetryConfig(max_retries=3, base_delay=0.01, max_delay=0.05))
        step = Step(name="retry_test", fn=fn, policy=policy)
        snap = StateSnapshot()
        result, trace = await execute_step(step, snap)
        assert result.is_ok
        assert result.value == "ok"
        assert trace.attempts == 3
        assert "retry" in trace.policy_decisions

    async def test_timeout(self) -> None:
        async def slow(snap: StateSnapshot) -> Result:
            await asyncio.sleep(10)
            return Result(value="late")

        policy = Policy(timeout=0.05)
        step = Step(name="slow", fn=slow, policy=policy)
        snap = StateSnapshot()
        result, trace = await execute_step(step, snap)
        assert result.is_error
        assert "timed out" in result.error
        assert "timeout" in trace.policy_decisions

    async def test_timeout_with_fallback(self) -> None:
        async def slow(snap: StateSnapshot) -> Result:
            await asyncio.sleep(10)
            return Result(value="late")

        async def backup(snap: StateSnapshot) -> Result:
            return Result(value="fallback_value")

        fb = Step(name="backup", fn=backup)
        policy = Policy(timeout=0.05, on_timeout="fallback")
        step = Step(name="slow", fn=slow, policy=policy, fallback=fb)
        snap = StateSnapshot()
        result, trace = await execute_step(step, snap)
        assert result.is_ok
        assert result.value == "fallback_value"
        assert "fallback" in trace.policy_decisions

    async def test_confidence_threshold_retry(self) -> None:
        call_count = 0

        async def fn(snap: StateSnapshot) -> Result:
            nonlocal call_count
            call_count += 1
            conf = 0.5 if call_count == 1 else 0.9
            return Result(value="answer", confidence=conf)

        policy = Policy(
            confidence_threshold=0.7,
            on_low_confidence="retry",
            retry=RetryConfig(max_retries=2, base_delay=0.01, max_delay=0.05),
        )
        step = Step(name="conf", fn=fn, policy=policy)
        snap = StateSnapshot()
        result, trace = await execute_step(step, snap)
        assert result.confidence == 0.9
        assert "low_confidence" in trace.policy_decisions

    async def test_confidence_threshold_escalate(self) -> None:
        async def fn(snap: StateSnapshot) -> Result:
            return Result(value="answer", confidence=0.3)

        policy = Policy(confidence_threshold=0.7, on_low_confidence="escalate")
        step = Step(name="esc", fn=fn, policy=policy)
        snap = StateSnapshot()
        result, trace = await execute_step(step, snap)
        assert "escalate" in trace.policy_decisions
        assert result.value == "answer"

    async def test_cost_exceeded(self) -> None:
        async def fn(snap: StateSnapshot) -> Result:
            return Result(value="expensive", cost=5.0)

        policy = Policy(max_cost=1.0)
        step = Step(name="costly", fn=fn, policy=policy)
        snap = StateSnapshot()
        result, trace = await execute_step(step, snap)
        assert result.is_error
        assert "Cost" in result.error
        assert "cost_exceeded" in trace.policy_decisions

    async def test_exhausted_continue(self) -> None:
        async def fn(snap: StateSnapshot) -> Result:
            return Result(error="always fails")

        policy = Policy(
            retry=RetryConfig(max_retries=1, base_delay=0.0011, max_delay=0.05),
            on_exhausted="continue",
        )
        step = Step(name="cont", fn=fn, policy=policy)
        snap = StateSnapshot()
        result, _trace = await execute_step(step, snap)
        assert result.is_error
        # on_exhausted="continue" means the flow can proceed

    async def test_exhausted_fallback(self) -> None:
        async def fn(snap: StateSnapshot) -> Result:
            return Result(error="always fails")

        async def backup(snap: StateSnapshot) -> Result:
            return Result(value="recovered")

        fb = Step(name="backup", fn=backup)
        policy = Policy(
            retry=RetryConfig(max_retries=1, base_delay=0.0011, max_delay=0.05),
            on_exhausted="fallback",
            fallback=fb,
        )
        step = Step(name="fails", fn=fn, policy=policy)
        snap = StateSnapshot()
        result, trace = await execute_step(step, snap)
        assert result.is_ok
        assert result.value == "recovered"
        assert "fallback" in trace.policy_decisions

    async def test_no_policy_defaults(self) -> None:
        async def fn(snap: StateSnapshot) -> Result:
            return Result(value=42)

        step = Step(name="simple", fn=fn)
        snap = StateSnapshot()
        result, trace = await execute_step(step, snap)
        assert result.value == 42
        assert trace.attempts == 1
        assert trace.policy_decisions == ()


class TestAdmissionDeniedIsTerminal:
    """A budget/admission denial must propagate out of the step engine, never a retried error."""

    async def test_admission_denied_propagates(self) -> None:
        import pytest

        from ai_arch_toolkit.core._metering._admission import AdmissionDenied
        from ai_arch_toolkit.core._state import State

        async def fn(snap: StateSnapshot) -> Result:
            raise AdmissionDenied(dimension="cost")

        with pytest.raises(AdmissionDenied):
            await execute_step(Step(name="denied", fn=fn), State().snapshot())

    async def test_admission_denied_is_not_retried(self) -> None:
        import pytest

        from ai_arch_toolkit.core._metering._admission import AdmissionDenied
        from ai_arch_toolkit.core._state import State

        calls = 0

        async def fn(snap: StateSnapshot) -> Result:
            nonlocal calls
            calls += 1
            raise AdmissionDenied(dimension="cost")

        step = Step(name="denied", fn=fn, policy=Policy(retry=RetryConfig(max_retries=3)))
        with pytest.raises(AdmissionDenied):
            await execute_step(step, State().snapshot())
        assert calls == 1  # terminal — the retry policy did not apply

    async def test_a_normal_exception_still_becomes_an_error_result(self) -> None:
        from ai_arch_toolkit.core._state import State

        async def fn(snap: StateSnapshot) -> Result:
            raise ValueError("boom")

        result, _ = await execute_step(Step(name="err", fn=fn), State().snapshot())
        assert result.is_error and result.error is not None and "boom" in result.error


def test_the_step_backoff_stays_finite_for_very_late_attempts() -> None:
    from ai_arch_toolkit.core._retry import RetryConfig
    from ai_arch_toolkit.core._step_engine import _compute_backoff

    policy = Policy(retry=RetryConfig(base_delay=1.0, max_delay=3.0))

    assert _compute_backoff(5_000, policy) <= 3.0


# --- Every decision path of the attempt loop, pinned before and after its rewrite ----------------


def _scripted(*outcomes: Result | Exception | float) -> Step:
    """A step that plays one outcome a call: a Result, a raised exception, or a sleep (seconds)."""
    queue = list(outcomes)

    async def fn(snap: StateSnapshot) -> Result:
        outcome = queue.pop(0)
        if isinstance(outcome, float):
            await asyncio.sleep(outcome)
            return Result(value="slept")
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    return Step(name="s", fn=fn)


def _dear_fallback(error: str | None = None) -> Step:
    """A fallback that writes a cost of $5 on its result, and fails if ``error`` says so."""
    result = Result(value=None if error else "fb", error=error, cost=5.0)

    async def fn(snap: StateSnapshot) -> Result:
        return result

    return Step(name="fallback", fn=fn)


def _fallback_step(value: str = "fb", *, sleep: float = 0.0, fails: bool = False) -> Step:
    async def fn(snap: StateSnapshot) -> Result:
        if sleep:
            await asyncio.sleep(sleep)
        if fails:
            raise RuntimeError("fallback broke")
        return Result(value=value)

    return Step(name="fallback", fn=fn, policy=Policy(timeout=0.01) if sleep else None)


_OK = Result(value="ok")
_LOW = Result(value="low", confidence=0.1)
_BAD = Result(error="bad")
_ONE_RETRY = RetryConfig(max_retries=1, base_delay=1e-9, max_delay=1e-9)

_PATHS = {
    "ok": ((_OK,), Policy(), ("ok", None), (), 1),
    "error then ok": ((_BAD, _OK), Policy(retry=_ONE_RETRY), ("ok", None), ("retry",), 2),
    "raise then ok": (
        (RuntimeError("x"), _OK),
        Policy(retry=_ONE_RETRY),
        ("ok", None),
        ("retry",),
        2,
    ),
    "exhausted halt": (
        (_BAD, _BAD),
        Policy(retry=_ONE_RETRY),
        (None, "bad"),
        ("retry", "halt"),
        2,
    ),
    "exhausted continue": (
        (_BAD,),
        Policy(on_exhausted="continue"),
        (None, "bad"),
        (),
        1,
    ),
    "exhausted fallback": (
        (_BAD,),
        Policy(on_exhausted="fallback", fallback=_fallback_step()),
        ("fb", None),
        ("fallback",),
        1,
    ),
    "exhausted fallback missing": (
        (_BAD,),
        Policy(on_exhausted="fallback"),
        (None, "bad"),
        (),
        1,
    ),
    "timeout halt, never retried": (
        (1.0, _OK),
        Policy(timeout=0.01, retry=_ONE_RETRY),
        (None, "Step timed out"),
        ("timeout",),
        1,
    ),
    "timeout fallback": (
        (1.0,),
        Policy(timeout=0.01, on_timeout="fallback", fallback=_fallback_step()),
        ("fb", None),
        ("timeout", "fallback"),
        1,
    ),
    "timeout fallback missing": (
        (1.0,),
        Policy(timeout=0.01, on_timeout="fallback"),
        (None, "Step timed out"),
        ("timeout",),
        1,
    ),
    "low confidence retried": (
        (_LOW, _OK),
        Policy(confidence_threshold=0.5, retry=_ONE_RETRY),
        ("ok", None),
        ("low_confidence", "retry"),
        2,
    ),
    "low confidence on the last attempt": (
        (_LOW,),
        Policy(confidence_threshold=0.5),
        ("low", None),
        ("low_confidence",),
        1,
    ),
    "low confidence fallback": (
        (_LOW,),
        Policy(confidence_threshold=0.5, on_low_confidence="fallback", fallback=_fallback_step()),
        ("fb", None),
        ("low_confidence", "fallback"),
        1,
    ),
    "low confidence fallback missing": (
        (_LOW,),
        Policy(confidence_threshold=0.5, on_low_confidence="fallback"),
        ("low", None),
        ("low_confidence",),
        1,
    ),
    "low confidence escalated": (
        (_LOW,),
        Policy(confidence_threshold=0.5, on_low_confidence="escalate"),
        ("low", None),
        ("low_confidence", "escalate"),
        1,
    ),
    "an escalated result over the cost limit": (
        (Result(value="low", confidence=0.1, cost=5.0),),
        Policy(confidence_threshold=0.5, on_low_confidence="escalate", max_cost=1.0),
        (None, "Cost exceeded limit 1.0: cost 5.0"),
        ("low_confidence", "escalate", "cost_exceeded"),
        1,
    ),
    "cost exceeded": (
        (Result(value="dear", cost=5.0),),
        Policy(max_cost=1.0),
        (None, "Cost exceeded limit 1.0: cost 5.0"),
        ("cost_exceeded",),
        1,
    ),
    "exhausted fallback over the cost limit": (
        (_BAD,),
        Policy(on_exhausted="fallback", fallback=_dear_fallback(), max_cost=1.0),
        (None, "Cost exceeded limit 1.0: cost 5.0"),
        ("fallback", "cost_exceeded"),
        1,
    ),
    "timeout fallback over the cost limit": (
        (1.0,),
        Policy(timeout=0.01, on_timeout="fallback", fallback=_dear_fallback(), max_cost=1.0),
        (None, "Cost exceeded limit 1.0: cost 5.0"),
        ("timeout", "fallback", "cost_exceeded"),
        1,
    ),
    "low confidence fallback over the cost limit": (
        (_LOW,),
        Policy(
            confidence_threshold=0.5,
            on_low_confidence="fallback",
            fallback=_dear_fallback(),
            max_cost=1.0,
        ),
        (None, "Cost exceeded limit 1.0: cost 5.0"),
        ("low_confidence", "fallback", "cost_exceeded"),
        1,
    ),
    "exhausted fallback within the cost limit": (
        (_BAD,),
        Policy(on_exhausted="fallback", fallback=_dear_fallback(), max_cost=5.0),
        ("fb", None),
        ("fallback",),
        1,
    ),
    "exhausted fallback that fails over the cost limit": (
        (_BAD,),
        Policy(on_exhausted="fallback", fallback=_dear_fallback("broke"), max_cost=1.0),
        (None, "broke"),
        ("fallback",),
        1,
    ),
    "timeout without a fallback under a cost limit": (
        (1.0,),
        Policy(timeout=0.01, on_timeout="fallback", max_cost=1.0),
        (None, "Step timed out"),
        ("timeout",),
        1,
    ),
    "a failure and its retry over the cost limit": (
        (Result(error="bad", cost=2.0), Result(value="ok", cost=3.0)),
        Policy(retry=_ONE_RETRY, max_cost=4.0),
        (None, "Cost exceeded limit 4.0: cost 5.0"),
        ("retry", "cost_exceeded"),
        2,
    ),
    "a failure and its retry within the cost limit": (
        (Result(error="bad", cost=2.0), Result(value="ok", cost=3.0)),
        Policy(retry=_ONE_RETRY, max_cost=5.0),
        ("ok", None),
        ("retry",),
        2,
    ),
    "a low confidence and its retry over the cost limit": (
        (Result(value="low", confidence=0.1, cost=2.0), Result(value="ok", cost=3.0)),
        Policy(retry=_ONE_RETRY, confidence_threshold=0.5, max_cost=4.0),
        (None, "Cost exceeded limit 4.0: cost 5.0"),
        ("low_confidence", "retry", "cost_exceeded"),
        2,
    ),
    "a low confidence and its fallback over the cost limit": (
        (Result(value="low", confidence=0.1, cost=2.0),),
        Policy(
            confidence_threshold=0.5,
            on_low_confidence="fallback",
            fallback=_dear_fallback(),
            max_cost=6.0,
        ),
        (None, "Cost exceeded limit 6.0: cost 7.0"),
        ("low_confidence", "fallback", "cost_exceeded"),
        1,
    ),
    "a low confidence with no fallback counts once": (
        (Result(value="low", confidence=0.1, cost=2.0),),
        Policy(confidence_threshold=0.5, on_low_confidence="fallback", max_cost=3.0),
        ("low", None),
        ("low_confidence",),
        1,
    ),
    "two failures and a fallback over the cost limit": (
        (Result(error="bad", cost=2.0), Result(error="bad", cost=2.0)),
        Policy(retry=_ONE_RETRY, on_exhausted="fallback", fallback=_dear_fallback(), max_cost=8.0),
        (None, "Cost exceeded limit 8.0: cost 9.0"),
        ("retry", "fallback", "cost_exceeded"),
        2,
    ),
    "a failure over the cost limit": (
        (Result(error="bad", cost=5.0),),
        Policy(max_cost=1.0),
        (None, "bad"),
        ("halt",),
        1,
    ),
    "fallback times out": (
        (_BAD,),
        Policy(on_exhausted="fallback", fallback=_fallback_step(sleep=1.0)),
        (None, "Fallback timed out"),
        ("fallback",),
        1,
    ),
    "fallback raises": (
        (_BAD,),
        Policy(on_exhausted="fallback", fallback=_fallback_step(fails=True)),
        (None, "Fallback failed: fallback broke"),
        ("fallback",),
        1,
    ),
}


@pytest.mark.parametrize("path", sorted(_PATHS))
async def test_every_decision_path_of_the_attempt_loop(path: str) -> None:
    outcomes, policy, (value, error), decisions, attempts = _PATHS[path]

    result, trace = await execute_step(_scripted(*outcomes), StateSnapshot(), policy=policy)

    assert (result.value, result.error) == (value, error)
    assert trace.policy_decisions == decisions
    assert trace.attempts == attempts


def _costing(*costs: Any, last: str, limit: float) -> Step:
    """A step whose attempts each write one of ``costs``, all replaced but the last: a retry's
    answer, or a fallback's after an error or a low confidence."""
    if last == "retry":
        results = [Result(error="bad", cost=cost) for cost in costs[:-1]]
        policy = Policy(max_cost=limit, retry=replace(_ONE_RETRY, max_retries=len(results)))
        return replace(_scripted(*results, Result(value="ok", cost=costs[-1])), policy=policy)
    weak = Result(value="low", confidence=0.1) if last == "weak fallback" else _BAD
    results = [replace(_BAD, cost=cost) for cost in costs[:-2]] + [replace(weak, cost=costs[-2])]
    policy = Policy(
        max_cost=limit,
        retry=replace(_ONE_RETRY, max_retries=len(results) - 1),
        confidence_threshold=0.5,
        on_exhausted="fallback",
        on_low_confidence="fallback",
        fallback=_scripted(Result(value="ok", cost=costs[-1])),
    )
    return replace(_scripted(*results), policy=policy)


@pytest.mark.parametrize(
    ("costs", "limit", "error"),
    [
        ((0.10, 0.20), 0.31, None),
        ((0.10, 0.20), 0.30, None),  # as floats they add up to 0.30000000000000004
        ((0.10, 0.20), 0.29, "Cost exceeded limit 0.29: cost 0.3"),
        ((0.10, 0.10, 0.10), 0.30, None),
        ((0.10,) * 10, 1.0, None),  # as floats, 0.9999999999999999
        ((0.10,) * 10, 0.999999999999, "Cost exceeded limit 0.999999999999: cost 1.0"),
        ((0.70, 0.10, 0.10), 0.90, None),
    ],
)
@pytest.mark.parametrize("last", ["retry", "fallback", "weak fallback"])
async def test_costs_add_up_exactly_against_the_limit(
    last: str, costs: tuple[float, ...], limit: float, error: str | None
) -> None:
    step = _costing(*costs, last=last, limit=limit)

    result, _ = await execute_step(step, StateSnapshot())

    assert result.error == error


_NO_AMOUNTS = [None, math.nan, math.inf, -math.inf, -0.10, "free"]


@pytest.mark.parametrize("cost", _NO_AMOUNTS, ids=repr)
@pytest.mark.parametrize("bad_one", [0, 1])
@pytest.mark.parametrize("last", ["retry", "fallback", "weak fallback"])
async def test_a_cost_that_is_no_amount_is_refused_under_a_limit(
    last: str, bad_one: int, cost: Any
) -> None:
    """Whichever attempt wrote it: nobody can tell what the step spent."""
    costs = [cost, 0.25] if bad_one == 0 else [0.25, cost]
    step = _costing(*costs, last=last, limit=100.0)

    result, trace = await execute_step(step, StateSnapshot())

    assert result.error == f"Cost exceeded limit 100.0: {cost!r} is not a cost (fail-closed)"
    assert trace.policy_decisions[-1] == "cost_exceeded"
    assert result.cost == 0.25  # what is known


@pytest.mark.parametrize("cost", _NO_AMOUNTS, ids=repr)
async def test_a_fallbacks_own_limit_refuses_a_cost_that_is_no_amount(cost: Any) -> None:
    own = replace(_scripted(Result(value="fb", cost=cost)), policy=Policy(max_cost=100.0))
    policy = Policy(on_exhausted="fallback", fallback=own)

    result, _ = await execute_step(_scripted(_BAD), StateSnapshot(), policy=policy)

    assert "is not a cost" in (result.error or "")


@pytest.mark.parametrize("cost", _NO_AMOUNTS, ids=repr)
async def test_a_step_without_a_limit_does_not_read_its_costs(cost: Any) -> None:
    """``Result(cost=response.cost)`` is ``None`` for a model without a price."""
    outcomes = (Result(error="bad", cost=cost), Result(value="ok", cost=cost))

    result, _ = await execute_step(
        _scripted(*outcomes), StateSnapshot(), policy=Policy(retry=_ONE_RETRY)
    )

    assert result.value == "ok" and result.cost is cost


async def test_a_step_without_fallback_uses_the_policys_and_its_own_wins() -> None:
    own = Step(name="s", fn=_scripted(_BAD).fn, fallback=_fallback_step("own"))
    policy = Policy(on_exhausted="fallback", fallback=_fallback_step("policy"))

    result, _ = await execute_step(own, StateSnapshot(), policy=policy)

    assert result.value == "own"


# ----------------------------------------------------------- a step that answers wrongly (RD12)


async def _returns_none(_snap: StateSnapshot) -> None:
    return None


async def _returns_text(_snap: StateSnapshot) -> str:
    return "hello"


def _not_async(_snap: StateSnapshot) -> Result:
    return Result(value=1)


async def _raises_without_a_message(_snap: StateSnapshot) -> Result:
    raise ValueError


@pytest.mark.parametrize(
    ("fn", "error"),
    [
        (_returns_none, "Step 's' returned None, not a Result"),
        (_returns_text, "Step 's' returned str, not a Result"),
        (_not_async, "Step 's' is not async: declare its function with 'async def'"),
        (_raises_without_a_message, "ValueError"),
    ],
)
@pytest.mark.parametrize("policy", [Policy(), Policy(timeout=5.0)])
async def test_a_step_that_answers_wrongly_says_what_is_wrong(
    fn: Any, error: str, policy: Policy
) -> None:
    result, trace = await execute_step(Step(name="s", fn=fn, policy=policy), StateSnapshot())

    assert result.error == error
    assert "timeout" not in trace.policy_decisions


async def test_a_fallback_that_answers_wrongly_says_what_is_wrong() -> None:
    async def broken(_snap: StateSnapshot) -> Result:
        return Result(error="bad")

    policy = Policy(on_exhausted="fallback", fallback=Step(name="fb", fn=cast(Any, _returns_none)))

    result, _ = await execute_step(Step(name="s", fn=broken, policy=policy), StateSnapshot())

    assert result.error == "Fallback failed: Step 'fb' returned None, not a Result"


# --------------------------------------- a timeout inside the step is not the step's (RC17)


@pytest.mark.parametrize("timeout", [None, 5.0])
@pytest.mark.parametrize(
    "raised",
    [
        ProviderTimeout("the provider took too long", delivery="indeterminate"),
        TimeoutError("read"),
    ],
)
async def test_a_timeout_raised_inside_a_step_is_an_error_like_any_other(
    raised: Exception, timeout: float | None
) -> None:
    calls = 0

    async def fn(_snap: StateSnapshot) -> Result:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise raised
        return Result(value="ok")

    policy = Policy(timeout=timeout, retry=RetryConfig(max_retries=1, base_delay=0.001))

    result, trace = await execute_step(Step(name="s", fn=fn, policy=policy), StateSnapshot())

    assert (result.value, trace.attempts, trace.policy_decisions) == ("ok", 2, ("retry",))


@pytest.mark.parametrize("field", ["on_exhausted", "on_low_confidence", "on_timeout"])
def test_a_policy_refuses_a_choice_it_does_not_have(field: str) -> None:
    with pytest.raises(ValueError, match=f"{field} must be one of .*got 'contineu'"):
        Policy(**cast(Any, {field: "contineu"}))
