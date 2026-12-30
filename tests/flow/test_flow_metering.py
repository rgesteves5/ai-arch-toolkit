"""The flow opens a run-scoped meter; LLM calls inside steps are metered and projected."""

from __future__ import annotations

import asyncio
import logging

import pytest

from ai_arch_toolkit.core._exceptions import APIError, RateLimitError
from ai_arch_toolkit.core._llm import LLM
from ai_arch_toolkit.core._metering._money import Money
from ai_arch_toolkit.core._metering._scope import MeterScope, RunConfig
from ai_arch_toolkit.core._policy import Policy
from ai_arch_toolkit.core._response import Response, Usage
from ai_arch_toolkit.core._retry import RetryConfig
from ai_arch_toolkit.core._server_tools import web_search
from ai_arch_toolkit.core._state import State, StateSnapshot
from ai_arch_toolkit.core._step import Result, Step
from ai_arch_toolkit.core._step_engine import execute_step
from ai_arch_toolkit.toolkit.budget import BudgetPolicy
from ai_arch_toolkit.toolkit.flow._flow import Flow, FlowStep
from tests.fake_provider import Reply, fake_llm

MODEL = "claude-sonnet-4-6"
UNPRICED = "claude-does-not-exist-9999"
USAGE = Usage(input_tokens=12, output_tokens=4)


def make_llm() -> LLM:
    llm, _ = fake_llm(Response(text="ok", usage=USAGE, model=MODEL), model=MODEL)
    return llm


def make_unpriced_llm() -> LLM:
    # A claude-prefixed model (so the provider constructs) that is absent from the pricing table.
    llm, _ = fake_llm(Response(text="ok", usage=USAGE, model=UNPRICED), model=UNPRICED)
    return llm


async def test_flow_meters_an_llm_call_inside_a_step():
    llm = make_llm()

    async def call_model(snap: StateSnapshot) -> Result:
        await llm.complete("hi")
        return Result(value="done")

    result = await Flow(Step(name="s", fn=call_model), name="metered").run(State())
    meter = result.trace.metadata["meter"]
    assert meter["llm_calls"] == 1
    assert meter["input_tokens"] == 12 and meter["output_tokens"] == 4
    assert meter["cost"] > 0 and not meter["over_budget"]


async def test_flow_accumulates_metering_across_steps():
    llm = make_llm()

    async def call_model(snap: StateSnapshot) -> Result:
        await llm.complete("hi")
        return Result(value="done")

    flow = Flow(
        Step(name="a", fn=call_model),
        Step(name="b", fn=call_model),
        name="two-step",
    )
    meter = (await flow.run(State())).trace.metadata["meter"]
    assert meter["llm_calls"] == 2 and meter["input_tokens"] == 24 and meter["output_tokens"] == 8


async def test_flow_without_an_llm_reports_zero_metering():
    async def noop(snap: StateSnapshot) -> Result:
        return Result(value="done")

    result = await Flow(Step(name="s", fn=noop), name="plain").run(State())
    meter = result.trace.metadata["meter"]
    assert meter["llm_calls"] == 0 and meter["cost"] == 0.0 and not meter["over_budget"]


async def test_parallel_dag_budget_denial_surfaces_and_does_not_hang():
    # Regression: the parallel DAG path used to swallow AdmissionDenied, leaving the denied node
    # un-marked -> infinite loop. wait_for guards against a re-introduced hang.
    llm = make_llm()

    async def call_model(snap: StateSnapshot) -> Result:
        await llm.complete("hi")
        return Result(value="ok")

    flow = Flow(
        FlowStep(step=Step(name="a", fn=call_model)),
        FlowStep(step=Step(name="b", fn=call_model)),
        FlowStep(step=Step(name="c", fn=call_model), after=("a", "b")),  # makes it a DAG
        name="par",
        budget_policy=BudgetPolicy(max_llm_calls=1),
    )
    result = await asyncio.wait_for(flow.run(State()), timeout=10)
    assert "budget_exceeded" in result.results


async def test_nested_flow_as_step_meters_without_crashing():
    # Regression: the meter scope used to live in the world layer, which as_step shared read-only
    # (MappingProxyType) -> TypeError swallowed -> inner flow silently failed.
    llm = make_llm()

    async def call_model(snap: StateSnapshot) -> Result:
        await llm.complete("hi")
        return Result(value="inner-done")

    inner = Flow(Step(name="inner_call", fn=call_model), name="inner")
    result = await Flow(inner, name="parent").run(State())
    # The nested call ran and metered under the parent scope (0 if the nested run had crashed).
    assert result.trace.metadata["meter"]["llm_calls"] == 1


async def test_iter_flow_abandonment_finalizes_the_scope():
    # Regression: scope.close() sat AFTER the try, so a GeneratorExit (consumer abandons the
    # stream) skipped it entirely — the STARTED op was never finalized. Now it's in a finally, so
    # aclose() runs it. (Driven through iter_flow directly so aclose hits the finally sync; via the
    # public flow.iter wrapper it runs at async-gen finalization instead of never.)
    from ai_arch_toolkit.toolkit.flow._executor import iter_flow

    llm = make_llm()

    async def start_stream(snap: StateSnapshot) -> Result:
        stream = llm.stream("hi")
        await stream.__anext__()  # the op starts with the first provider attempt, never drained
        return Result(value="started")

    state = State()
    gen = iter_flow(Flow(Step(name="s", fn=start_stream), name="f"), state)
    async for ev in gen:
        if ev.type == "step_end":
            break  # abandon before flow_end
    await gen.aclose()  # runs the finally -> scope.close()

    assert gen.meter_scope is not None
    snap = gen.meter_scope.snapshot()
    # close() incompleted the op, bounded by its worst case (D49)
    assert snap.llm_calls == 1
    assert (snap.unknown_cost_count, snap.uncertain_cost_count) == (0, 1)


async def test_policy_max_cost_trips_on_metered_spend():
    # fase 6: a per-step Policy.max_cost is enforced against the step's METERED span cost, even
    # when the Result carries no manual cost annotation.
    llm = make_llm()

    async def call(snap: StateSnapshot) -> Result:
        await llm.complete("hi")
        return Result(value="done")  # no cost= annotation; the meter is the only source

    step = Step(name="s", fn=call, policy=Policy(max_cost=1e-6))  # priced call exceeds this
    with MeterScope(RunConfig()) as scope:  # measure-only; the step opens its own span
        result, trace = await execute_step(step, StateSnapshot())
    assert result.is_error and "cost_exceeded" in trace.policy_decisions
    assert scope.snapshot().llm_calls == 1


async def test_policy_max_cost_isolates_to_the_step_span():
    # A per-step max_cost counts only THAT step's metered span, not sibling/prior steps sharing the
    # run — the reason it projects a span instead of a run-cumulative delta.
    llm = make_llm()

    async def call(snap: StateSnapshot) -> Result:
        await llm.complete("hi")
        return Result(value="ok")

    one = (await Flow(Step(name="p", fn=call), name="probe").run(State())).total_cost
    assert one > 0

    # Step "a" (uncapped) settles its cost into the shared run first; step "b"'s cap admits its own
    # single call (~one) but the run cumulative (a+b ≈ 2·one) would trip it if the span leaked.
    flow = Flow(
        Step(name="a", fn=call),
        Step(name="b", fn=call, policy=Policy(max_cost=one * 1.5)),
        name="iso",
    )
    result = await flow.run(State())
    b = result.trace.step("b")
    assert b is not None and "cost_exceeded" not in b.policy_decisions  # counted only b's own call
    assert result.meter.llm_calls == 2  # both ran


async def test_policy_max_cost_sums_annotation_and_metered_span():
    # Policy.max_cost checks result.cost (manual annotation) PLUS the step's metered span cost —
    # neither alone exceeds the cap here, their sum does.
    llm = make_llm()

    async def probe_call(snap: StateSnapshot) -> Result:
        await llm.complete("hi")
        return Result(value="ok")

    one = (await Flow(Step(name="p", fn=probe_call), name="probe").run(State())).total_cost
    assert one > 0

    async def call_and_annotate(snap: StateSnapshot) -> Result:
        await llm.complete("hi")  # metered span ≈ one
        return Result(value="ok", cost=one)  # manual annotation ≈ one

    step = Step(name="s", fn=call_and_annotate, policy=Policy(max_cost=one * 1.5))
    with MeterScope(RunConfig()) as scope:  # noqa: F841 — binds the ambient meter
        result, trace = await execute_step(step, StateSnapshot())
    assert result.is_error and "cost_exceeded" in trace.policy_decisions  # one + one > 1.5·one


_CALL = 12 * 3e-6 + 4 * 15e-6  # USD of one call of make_llm()


def _with_backup(main, *, limit: float, backup=None) -> Flow:
    """A step that ``main`` fails, its backup (one call) and a step that reads the answer."""
    llm = make_llm()

    async def answers(snap: StateSnapshot) -> Result:
        await llm.complete("hi")
        return Result(value="backup", artifacts={"answer": "backup"})

    async def reads(snap: StateSnapshot) -> Result:
        return Result(value=snap.get("answer", "no answer"))

    policy = Policy(max_cost=limit, timeout=0.05, on_timeout="fallback", on_exhausted="fallback")
    step = Step(name="s", fn=main, policy=policy, fallback=Step(name="b", fn=backup or answers))
    return Flow(step, Step(name="reads", fn=reads), name="backed")


async def test_a_backup_after_an_error_counts_in_the_steps_max_cost():
    llm = make_llm()

    async def main(snap: StateSnapshot) -> Result:
        await llm.complete("hi")
        return Result(error="bad")

    over = await _with_backup(main, limit=_CALL * 1.5).run(State())
    within = await _with_backup(main, limit=_CALL * 2.5).run(State())

    assert "Cost exceeded" in str(over.results["s"].error)
    assert over.trace.steps[0].policy_decisions == ("fallback", "cost_exceeded")
    # on_exhausted="fallback" lets a flow go on after a failed step: the next one has no answer.
    assert over.error is None and over.results["reads"].value == "no answer"
    assert within.results["s"].is_ok and within.results["reads"].value == "backup"


async def test_a_backup_after_a_timeout_counts_in_the_steps_max_cost():
    llm = make_llm()

    async def main(snap: StateSnapshot) -> Result:
        await llm.complete("hi")
        await asyncio.sleep(5)
        return Result(value="late")

    over = await _with_backup(main, limit=_CALL * 1.5).run(State())
    within = await _with_backup(main, limit=_CALL * 2.5).run(State())

    assert over.trace.steps[0].policy_decisions == ("timeout", "fallback", "cost_exceeded")
    assert "Cost exceeded" in str(over.results["s"].error)
    assert within.results["reads"].value == "backup"


@pytest.mark.parametrize(("limit", "kept"), [(0.05, False), (1.0, True)])
async def test_a_failed_call_counts_at_its_worst_case_beside_the_backup(limit, kept):
    # 4,096 output tokens at $15 a million: at most $0.06, which may have been billed (D49).
    llm, _ = fake_llm(APIError(503, "down"), model=MODEL)

    async def main(snap: StateSnapshot) -> Result:
        await llm.complete("hi")
        return Result(value="never")

    result = await _with_backup(main, limit=limit).run(State())

    assert result.results["s"].is_ok is kept


async def _refused(snap: StateSnapshot) -> Result:
    await fake_llm(RateLimitError(429, "slow down"), model=MODEL)[0].complete("hi")
    return Result(value="never")


async def _searches(snap: StateSnapshot) -> Result:
    await make_llm().complete("hi", tools=[web_search()])
    raise ValueError("could not read it")


async def _stops_reading(snap: StateSnapshot) -> Result:
    response = Response(text="abc", usage=USAGE, model=MODEL)
    llm, _ = fake_llm(Reply(response=response, chunks=["a", "b", "c"]), model=MODEL)
    async for _ in llm.stream("hi"):
        raise ValueError("could not read it")
    return Result(value="never")


@pytest.mark.parametrize("main", [_refused, _searches, _stops_reading])
async def test_a_cost_nobody_knows_does_not_drop_a_backups_answer(main):
    # A 429 costs nothing. A provider's search and a stream left open have no bound: that refuses
    # a step's own answer, not the one its backup gave after the failure.
    result = await _with_backup(main, limit=1.0).run(State())

    assert result.results["reads"].value == "backup"


@pytest.mark.parametrize("late", [False, True])
@pytest.mark.parametrize("written", [False, True])
async def test_a_cost_the_backup_writes_adds_to_what_the_failed_attempt_spent(written, late):
    # The first attempt's money, metered or written on its result, is never the backup's.
    llm = make_llm()

    async def main(snap: StateSnapshot) -> Result:
        if written:
            return Result(error="bad", cost=_CALL)
        await llm.complete("hi")
        if late:
            await asyncio.sleep(5)
        return Result(error="bad")

    async def backup(snap: StateSnapshot) -> Result:  # it pays a service the meter does not see
        return Result(value="ok", cost=_CALL, artifacts={"answer": "ok"})

    over = await _with_backup(main, limit=_CALL * 1.5, backup=backup).run(State())
    within = await _with_backup(main, limit=_CALL * 2.5, backup=backup).run(State())

    assert "Cost exceeded" in str(over.results["s"].error)
    assert over.trace.steps[0].cost == pytest.approx(_CALL * 2)
    assert within.results["reads"].value == "ok"


# What an attempt spends and how it ends: the calls the meter sees, the calls' worth it declares on
# its result for a service the meter does not see, and its end.
type _Attempt = tuple[int, int, str]
_FREE: _Attempt = (0, 0, "ok")

# Each path spends two calls' worth in all: what the meter saw plus every cost that was declared,
# whichever attempt spent it and whatever became of that attempt.
_SPENDS: dict[str, tuple[list[_Attempt], _Attempt | None]] = {
    # One attempt with both kinds of cost counts the same however it ends.
    "an answer": ([(1, 1, "ok")], None),
    "an error, retried": ([(1, 1, "bad"), _FREE], None),
    "an error, then the fallback": ([(1, 1, "bad")], _FREE),
    "a weak answer, retried": ([(1, 1, "low"), _FREE], None),
    "a weak answer, then the fallback": ([(1, 1, "low")], _FREE),
    "a weak answer, kept": ([(1, 1, "low")], None),
    "a fallback after an error": ([(0, 0, "bad")], (1, 1, "ok")),
    "a fallback after a timeout": ([(0, 0, "late")], (1, 1, "ok")),
    "a fallback after a weak answer": ([(0, 0, "low")], (1, 1, "ok")),
    # Two attempts, each with one kind of cost: never taken for the same money.
    "metered, then declared": ([(1, 0, "bad"), (0, 1, "bad")], _FREE),
    "declared, then metered": ([(0, 1, "bad"), (1, 0, "bad")], _FREE),
    "metered, then a declared answer": ([(1, 0, "bad"), (0, 1, "ok")], None),
    "declared, then metered and timed out": ([(0, 1, "bad"), (1, 0, "late")], _FREE),
    "metered and weak, then declared": ([(1, 0, "low"), (0, 1, "bad")], _FREE),
    "metered, then declared and weak": ([(1, 0, "bad"), (0, 1, "low")], _FREE),
    "metered, then a declared fallback": ([(1, 0, "bad")], (0, 1, "ok")),
    "declared, then a metered fallback": ([(0, 1, "bad")], (1, 0, "ok")),
    "timed out, then a declared fallback": ([(1, 0, "late")], (0, 1, "ok")),
}


def _spender(name: str, attempts: list[_Attempt], policy: Policy | None = None) -> Step:
    """A step whose calls spend and end as ``attempts`` say, one after the other."""
    llm, queue = make_llm(), list(attempts)

    async def fn(_snap: StateSnapshot) -> Result:
        calls, declared, end = queue.pop(0)
        for _ in range(calls):
            await llm.complete("hi")
        if end == "late":
            await asyncio.sleep(5)
        error, confidence = "bad" if end == "bad" else None, 0.1 if end == "low" else None
        return Result(value=name, cost=declared * _CALL, error=error, confidence=confidence)

    return Step(name=name, fn=fn, policy=policy)


@pytest.mark.parametrize(("limit", "fits"), [(1.5, False), (2.0, True), (2.5, True)])
@pytest.mark.parametrize("path", sorted(_SPENDS))
async def test_a_declared_cost_adds_to_the_metered_one_on_every_path(
    path: str, limit: float, fits: bool
) -> None:
    attempts, backup = _SPENDS[path]
    weak_first = len(attempts) > 1 and attempts[0][2] == "low"
    policy = Policy(
        max_cost=_CALL * limit,
        timeout=0.05 if any(end == "late" for _, _, end in attempts) else None,
        confidence_threshold=0.5,
        retry=RetryConfig(max_retries=len(attempts) - 1, base_delay=1e-9, max_delay=1e-9),
        fallback=_spender("backup", [backup]) if backup else None,
        on_exhausted="fallback",
        on_timeout="fallback",
        on_low_confidence="retry" if weak_first else "fallback",
    )
    with MeterScope():
        result, trace = await execute_step(_spender("s", attempts, policy), StateSnapshot())

    assert result.is_ok is fits, result.error
    assert ("cost_exceeded" in trace.policy_decisions) is not fits
    if not fits:
        assert Money.from_usd(result.cost) == Money.from_usd(_CALL * 2)


@pytest.mark.parametrize(("limit", "fits"), [(1.5, False), (2.0, True), (2.5, True)])
@pytest.mark.parametrize("weak", [False, True])
async def test_a_fallbacks_own_limit_adds_what_it_declares_to_what_was_metered(
    weak: bool, limit: float, fits: bool
) -> None:
    """Its own limit counts the fallback alone, not the call of the attempt before it."""
    own = _spender("backup", [(1, 1, "ok")], Policy(max_cost=_CALL * limit))
    policy = Policy(
        confidence_threshold=0.5,
        fallback=own,
        on_exhausted="fallback",
        on_low_confidence="fallback",
    )
    step = _spender("s", [(1, 0, "low" if weak else "bad")], policy)
    with MeterScope():
        result, _ = await execute_step(step, StateSnapshot())

    assert result.is_ok is fits, result.error


async def test_unpriced_model_never_runs_under_a_budget():
    # D16: under a meter, a model without a price fails before any request, even with
    # unpriced="allow" (which governs unknown costs of priced calls, e.g. server tools).
    for unpriced in ("fail_closed", "allow"):
        llm = make_unpriced_llm()

        async def call(snap: StateSnapshot, llm: LLM = llm) -> Result:
            await llm.complete("hi")
            return Result(value="ok")

        flow = Flow(
            Step(name="a", fn=call),
            name="unpriced",
            budget_policy=BudgetPolicy(max_cost=1.0, unpriced=unpriced),
        )
        result = await flow.run(State())
        assert "No price for model 'claude-does-not-exist-9999'" in str(result.results["a"].error)
        assert result.trace.metadata["meter"]["llm_calls"] == 0


async def test_unknown_cost_fails_closed_under_a_cost_cap_end_to_end():
    # Phase A, end-to-end: once a call settles with an unknown cost under a max_cost cap, the next
    # op is denied (fail_closed default) — the unbounded spend can't be admitted. Server tools
    # are the unknown here: their charge is not in the token counts.
    llm = make_llm()

    async def call(snap: StateSnapshot) -> Result:
        await llm.complete("hi", tools=[web_search()])
        return Result(value="ok")

    flow = Flow(
        Step(name="a", fn=call),
        Step(name="b", fn=call),
        name="unpriced",
        budget_policy=BudgetPolicy(max_cost=1.0),
    )
    result = await flow.run(State())
    assert "budget_exceeded" in result.results  # 2nd call denied: a prior cost was unknown
    meter = result.trace.metadata["meter"]
    assert meter["llm_calls"] == 1 and meter["cost_uncertain"] is True


async def test_unknown_cost_allowed_when_unpriced_is_allow():
    # The opt-out: unpriced="allow" lets both calls run even though cost can't be bounded.
    llm = make_llm()

    async def call(snap: StateSnapshot) -> Result:
        await llm.complete("hi", tools=[web_search()])
        return Result(value="ok")

    flow = Flow(
        Step(name="a", fn=call),
        Step(name="b", fn=call),
        name="unpriced-allow",
        budget_policy=BudgetPolicy(max_cost=1.0, unpriced="allow"),
    )
    result = await flow.run(State())
    assert "budget_exceeded" not in result.results
    assert result.trace.metadata["meter"]["llm_calls"] == 2


async def test_stream_context_manager_error_does_not_settle_as_success():
    # N5: an exception mid-`async for` must leave the stream op INCOMPLETE (unknown cost) at scope
    # close, not settle it as a clean (under-recorded) success.
    llm = make_llm()
    scope = MeterScope(RunConfig())
    with scope, pytest.raises(ValueError):
        async with llm.stream("hi") as s:
            async for _chunk in s:
                raise ValueError("mid-stream boom")
    snap = scope.snapshot()
    assert snap.llm_calls == 1 and (snap.unknown_cost_count, snap.uncertain_cost_count) == (0, 1)


async def test_stream_events_context_manager_error_does_not_settle_as_success():
    # Same invariant as the stream() N5 regression, for the RICH stream_events() variant — the
    # original N5 fix missed RichStreamResponse/SyncRichStreamResponse.
    llm = make_llm()
    scope = MeterScope(RunConfig())
    with scope, pytest.raises(ValueError):
        async with llm.stream_events("hi") as s:
            async for _ev in s:
                raise ValueError("mid-stream boom")
    snap = scope.snapshot()
    assert snap.llm_calls == 1 and (snap.unknown_cost_count, snap.uncertain_cost_count) == (0, 1)


async def test_stream_clean_early_break_stays_incomplete_not_settled(caplog):
    # 1(a): a CLEAN early break out of a metered stream (partial consume, no exception) must leave
    # the op INCOMPLETE (unknown cost) — a partial stream's usage is unreliable (some providers
    # report it only in the final chunk), so it must NOT settle as a clean success. The partial
    # `.response` stays available (settle is decoupled from response-building), and the store logs
    # no double-terminal warning: the op is latched abandoned before it fails, so its settling
    # finalizer skips the settle instead of replaying over the failed op.
    llm = make_llm()
    scope = MeterScope(RunConfig())
    with caplog.at_level(logging.WARNING), scope:
        async with llm.stream("hi") as s:
            async for _chunk in s:
                break  # abandon after the first chunk, before the stream drains
    snap = scope.snapshot()
    assert snap.llm_calls == 1 and (snap.unknown_cost_count, snap.uncertain_cost_count) == (0, 1)
    assert s.response is not None and s.response.text == "ok"  # partial kept, not discarded
    assert s.response.attempts[0].error_type == "StreamAbandoned"
    assert "keeping the first outcome" not in caplog.text  # no spurious re-terminal warning


async def test_stream_events_clean_early_break_stays_incomplete_not_settled():
    # Same 1(a) invariant for the RICH stream_events() variant (RichStreamResponse.__aexit__).
    llm = make_llm()
    scope = MeterScope(RunConfig())
    with scope:
        async with llm.stream_events("hi") as s:
            async for _ev in s:
                break
    snap = scope.snapshot()
    assert snap.llm_calls == 1 and (snap.unknown_cost_count, snap.uncertain_cost_count) == (0, 1)


def test_sync_stream_clean_early_break_stays_incomplete_not_settled():
    # The sync wrapper reuses the async lifecycle finalizer, so a clean early break out of
    # `stream_sync()` must fail the op closed too, not settle a partial.
    llm = make_llm()
    scope = MeterScope(RunConfig())
    with scope, llm.stream_sync("hi") as s:
        for _chunk in s:
            break
    snap = scope.snapshot()
    assert snap.llm_calls == 1 and (snap.unknown_cost_count, snap.uncertain_cost_count) == (0, 1)


async def test_step_spans_are_reclaimed_not_leaked():
    # N4: each per-step cost-cap span is dropped when its context manager exits, so a cyclic run
    # can't accumulate one _Span per step per iteration. Accounting survives the reclamation.
    llm = make_llm()

    async def call(snap: StateSnapshot) -> Result:
        await llm.complete("hi")
        return Result(value="ok")

    step = Step(name="s", fn=call, policy=Policy(max_cost=1000.0))  # opens a step span each run
    with MeterScope(RunConfig()) as scope:
        for _ in range(20):
            await execute_step(step, StateSnapshot())
    assert len(scope._store._spans) == 1  # only the run root remains
    assert scope.snapshot().llm_calls == 20  # accounting intact through the drops


async def test_policy_max_cost_fails_closed_on_unknown_cost():
    # decision #4: a per-step max_cost must fail CLOSED when the step's call can't be priced
    # (a server tool; an unpriced model never runs under a meter) — even under a huge cap,
    # unbounded spend must not pass.
    llm = make_llm()

    async def call(snap: StateSnapshot) -> Result:
        await llm.complete("hi", tools=[web_search()])
        return Result(value="ok")

    step = Step(
        name="s", fn=call, policy=Policy(max_cost=1000.0)
    )  # generous cap, but cost unknown
    with MeterScope(RunConfig()) as scope:
        result, trace = await execute_step(step, StateSnapshot())
    assert result.is_error and "cost_exceeded" in trace.policy_decisions
    assert scope.snapshot().unknown_cost_count == 1


async def test_policy_max_cost_fails_closed_on_undrained_stream():
    # finding 3: a step that opens a metered stream and returns WITHOUT draining it leaves the op
    # IN FLIGHT — its cost is not committed to the step span, so the committed span total reads $0.
    # A per-step max_cost must fail CLOSED on that indeterminate spend (the span has a live op),
    # not wave the step through under a generous cap.
    llm = make_llm()
    kept = []

    async def call(snap: StateSnapshot) -> Result:
        kept.append(llm.stream("hi"))  # reserved at creation, may be read later -> stays pending
        return Result(value="leaked")

    step = Step(
        name="s", fn=call, policy=Policy(max_cost=1000.0)
    )  # generous cap, but op in flight
    scope = MeterScope(RunConfig())
    with scope:
        result, trace = await execute_step(step, StateSnapshot())
        assert scope.has_live_ops(
            scope.run_span_id
        )  # the leaked op is live -> span read as unbounded
    assert result.is_error and "cost_exceeded" in trace.policy_decisions
    # The leaked op never reached the provider, so close() released it: no count, no unknown cost.
    snap = scope.snapshot()
    assert snap.llm_calls == 0 and snap.unknown_cost_count == 0


@pytest.mark.parametrize(("limit", "error"), [(1e-9, "Cost exceeded limit 1e-09"), (1.0, None)])
async def test_a_fallbacks_own_max_cost_counts_what_it_spent(
    limit: float, error: str | None
) -> None:
    llm, _ = fake_llm()

    async def broken(_snap: StateSnapshot) -> Result:
        await llm.complete("first")
        return Result(error="broken")

    async def backup(_snap: StateSnapshot) -> Result:
        return Result(value=(await llm.complete("second")).text)

    step = Step(
        name="s",
        fn=broken,
        policy=Policy(on_exhausted="fallback"),
        fallback=Step(name="backup", fn=backup, policy=Policy(max_cost=limit)),
    )

    result = await Flow(step, name="f").run(State())

    ended = result.results["s"].error
    assert (ended is None) if error is None else (ended or "").startswith(error)
    metered = result.trace.steps[0].metered
    assert metered is not None and metered.llm_calls == 2


async def test_a_fallback_over_its_own_limit_is_counted_once_after_a_weak_answer() -> None:
    """The step's own limit is not checked on top of it: one reason, and the money really spent."""
    policy = Policy(max_cost=_CALL * 1.5, confidence_threshold=0.5, on_low_confidence="fallback")
    llm = make_llm()

    async def weak(_snap: StateSnapshot) -> Result:
        await llm.complete("hi")
        return Result(value="weak", confidence=0.1)

    async def backup(_snap: StateSnapshot) -> Result:
        return Result(value=(await llm.complete("hi")).text)

    own = Step(name="b", fn=backup, policy=Policy(max_cost=_CALL * 0.5))
    step = Step(name="s", fn=weak, policy=policy, fallback=own)
    result = await Flow(step, name="f").run(State())

    assert result.trace.steps[0].policy_decisions == (
        "low_confidence",
        "fallback",
        "cost_exceeded",
    )
    assert result.results["s"].cost == pytest.approx(_CALL)


async def test_a_fallback_that_breaks_after_a_weak_answer_keeps_its_own_error() -> None:
    policy = Policy(max_cost=_CALL * 0.5, confidence_threshold=0.5, on_low_confidence="fallback")

    async def weak(_snap: StateSnapshot) -> Result:
        await make_llm().complete("hi")
        return Result(value="weak", confidence=0.1)

    async def backup(_snap: StateSnapshot) -> Result:
        raise ValueError("backup broke")

    step = Step(name="s", fn=weak, policy=policy, fallback=Step(name="b", fn=backup))
    result = await Flow(step, name="f").run(State())

    assert "backup broke" in (result.results["s"].error or "")


@pytest.mark.parametrize("weak", [False, True])
async def test_a_fallbacks_own_limit_counts_only_the_spend_that_is_known(weak: bool) -> None:
    """A provider's search has no bound: only the cost it declares is held to the limit."""
    policy = Policy(
        on_exhausted="fallback", confidence_threshold=0.5, on_low_confidence="fallback"
    )

    async def main(_snap: StateSnapshot) -> Result:
        return Result(value="weak", confidence=0.1) if weak else Result(error="bad")

    async def backup(_snap: StateSnapshot) -> Result:
        response = await make_llm().complete("hi", tools=[web_search()])
        return Result(value=response.text, cost=_CALL)

    own = Step(name="b", fn=backup, policy=Policy(max_cost=_CALL * 1.5))
    step = Step(name="s", fn=main, policy=policy, fallback=own)
    result = await Flow(step, name="f").run(State())

    assert result.results["s"].is_ok


async def test_policy_max_cost_does_not_trip_when_unmetered():
    # Same step with no bound meter and no annotation -> zero cost -> no cost_exceeded.
    llm = make_llm()

    async def call(snap: StateSnapshot) -> Result:
        await llm.complete("hi")
        return Result(value="done")

    step = Step(name="s", fn=call, policy=Policy(max_cost=1e-6))
    result, trace = await execute_step(step, StateSnapshot())
    assert result.is_ok and "cost_exceeded" not in trace.policy_decisions


async def test_flow_result_accessors_are_meter_derived():
    # meter / usage / total_cost all project from the run's meter scope (single source of truth).
    llm = make_llm()

    async def call_model(snap: StateSnapshot) -> Result:
        await llm.complete("hi")
        return Result(value="done")

    result = await Flow(Step(name="s", fn=call_model), name="m").run(State())
    report = result.meter
    assert report is not None
    assert report.llm_calls == 1 and report.input_tokens == 12 and report.output_tokens == 4
    assert result.usage.input_tokens == 12 and result.usage.output_tokens == 4
    assert result.total_cost == report.cost > 0


async def test_per_run_budget_policy_enforces_without_a_construction_budget():
    # A flow built with no budget can still be capped per run.
    llm = make_llm()

    async def call_model(snap: StateSnapshot) -> Result:
        await llm.complete("hi")
        return Result(value="ok")

    flow = Flow(
        Step(name="a", fn=call_model),
        Step(name="b", fn=call_model),
        name="per-run",
    )
    result = await flow.run(State(), budget_policy=BudgetPolicy(max_llm_calls=1))
    assert "budget_exceeded" in result.results
    assert result.trace.metadata["meter"]["llm_calls"] == 1


async def test_per_run_budget_policy_overrides_the_construction_one():
    # A stricter construction budget is loosened for a single run by the per-run override.
    llm = make_llm()

    async def call_model(snap: StateSnapshot) -> Result:
        await llm.complete("hi")
        return Result(value="ok")

    flow = Flow(
        Step(name="a", fn=call_model),
        Step(name="b", fn=call_model),
        name="override",
        budget_policy=BudgetPolicy(max_llm_calls=1),  # would deny the 2nd call
    )
    result = await flow.run(State(), budget_policy=BudgetPolicy(max_llm_calls=5))
    assert "budget_exceeded" not in result.results
    assert result.trace.metadata["meter"]["llm_calls"] == 2


async def test_nested_flow_budget_denial_surfaces_at_the_owner():
    # A nested (inherited-scope) flow re-raises AdmissionDenied so the OWNING flow converts it once
    # at the top — instead of burying budget_exceeded in the nested result and running on.
    llm = make_llm()

    async def call(snap: StateSnapshot) -> Result:
        await llm.complete("hi")
        return Result(value="x")

    inner = Flow(Step(name="inner_call", fn=call), name="inner")
    parent = Flow(inner, name="parent", budget_policy=BudgetPolicy(max_llm_calls=0))
    result = await parent.run(State())
    assert "budget_exceeded" in result.results  # surfaced in the parent's results


@pytest.mark.parametrize(
    ("policy", "reached"),
    [
        (BudgetPolicy(max_llm_calls=2), True),
        (BudgetPolicy(max_cost=_CALL * 2.5, reserve="strict"), False),  # refused before the cap
    ],
)
async def test_a_step_that_catches_a_refusal_ends_well_and_the_run_does_not_say_so(
    policy: BudgetPolicy, reached: bool
) -> None:
    llm = make_llm()
    refused: list[Exception] = []

    async def partial(_snap: StateSnapshot) -> Result:
        for _ in range(3):
            try:
                await llm.complete("hi", max_tokens=4)
            except Exception as exc:  # a refusal is one too
                refused.append(exc)
        return Result(value="partial")

    result = await Flow(Step(name="s", fn=partial), name="f", budget_policy=policy).run(State())

    assert refused
    assert (result.error, result.denied_by) == (None, None)
    assert result.meter is not None and result.meter.over_budget is reached
