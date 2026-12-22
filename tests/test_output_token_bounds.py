"""The worst case holds the output tokens the adapter sends, not the ``LLM``'s default (RC10)."""

from __future__ import annotations

from typing import Any

import pytest

from ai_arch_toolkit.core import LLM, AdmissionDenied, MeterScope, Money, RunConfig, Usage, user
from ai_arch_toolkit.core._metering._admission import ResourceLimits
from ai_arch_toolkit.core._metering._operation import OperationRequest
from ai_arch_toolkit.core._metering._store import SharedMeter
from ai_arch_toolkit.core._metering._worst_case import worst_case
from ai_arch_toolkit.core._pricing import ModelPricing, PricingRegistry
from ai_arch_toolkit.core._providers._base import Answer
from ai_arch_toolkit.core._response import Response
from ai_arch_toolkit.toolkit.budget import BudgetController, BudgetPolicy
from tests.provider_calls import prepare

MULTI_AGENT = "grok-4.20-multi-agent"


@pytest.mark.parametrize(
    ("model", "options", "bound"),
    [
        ("gpt-5.5", {"max_tokens": 4096}, 4096),
        ("gpt-5.5", {"max_tokens": 4096, "max_completion_tokens": 100_000}, 100_000),
        ("claude-sonnet-4-6", {"max_tokens": 4096, "thinking": True}, 4096),
        ("claude-sonnet-4-5", {"max_tokens": 4096, "thinking": True}, 14_096),
        ("claude-haiku-4-5", {"max_tokens": 4096, "thinking_budget": 2_000}, 6_096),
        ("gemini-3.5-flash", {"max_tokens": 4096}, 4096),
        ("gemini-3.5-flash", {"max_output_tokens": 20_000}, 20_000),
        ("muse-spark-1.3", {"max_tokens": 4096}, 4096),
        ("grok-4.5", {"max_tokens": 4096}, 4096),
        (MULTI_AGENT, {"max_tokens": 4096}, None),
        ("gpt-5.5", {}, None),
        ("gemini-3.5-flash", {}, None),
        ("grok-4.5", {}, None),
    ],
)
def test_each_adapter_says_the_limit_it_sends(
    model: str, options: dict[str, Any], bound: int | None
) -> None:
    provider = LLM(model, api_key="test")._provider

    assert provider.output_token_bound(prepare(provider, [user("hi")], **options)) == bound


@pytest.mark.parametrize(
    ("options", "bound"),
    [
        ({"max_tokens": 10}, 10),
        ({"max_tokens": 10, "max_completion_tokens": 500}, 500),
        ({}, None),
    ],
)
def test_a_compatible_server_says_the_limit_it_is_sent(
    options: dict[str, Any], bound: int | None
) -> None:
    provider = LLM("local-model", base_url="http://localhost:1/v1")._provider

    assert provider.output_token_bound(prepare(provider, [user("hi")], **options)) == bound


def _strict(max_cost: float) -> RunConfig:
    return RunConfig(
        controller=BudgetController(BudgetPolicy(max_cost=max_cost, reserve="strict"))
    )


def _shared(max_cost: float) -> RunConfig:
    return RunConfig(shared=SharedMeter(ResourceLimits(max_cost=Money.from_usd(max_cost))))


def _offline(model: str) -> tuple[LLM, list[object]]:
    """A real adapter that prepares its requests and records them instead of sending them."""
    llm = LLM(model, api_key="test")
    sent: list[object] = []

    async def complete(prepared: object) -> Answer:
        sent.append(prepared)
        return Answer(Response(text="ok", usage=Usage(output_tokens=1), model=model), True)

    llm._provider.complete = complete  # type: ignore[method-assign]
    return llm, sent


@pytest.mark.parametrize("config", [_strict, _shared])
@pytest.mark.parametrize(
    ("model", "options", "holds"),
    [
        # 100,000 tokens at $30 per million; the LLM's default of 4096 would hold $0.12.
        ("gpt-5.5", {"max_completion_tokens": 100_000}, 3.00),
        # 4096 tokens and a thinking budget of 10,000 at $5 per million, against $0.02.
        ("claude-haiku-4-5", {"thinking": True}, 0.07),
    ],
)
async def test_a_cap_below_what_the_request_may_cost_refuses_it(
    config: Any, model: str, options: dict[str, Any], holds: float
) -> None:
    llm, sent = _offline(model)

    with MeterScope(config(holds * 0.9)), pytest.raises(AdmissionDenied):
        await llm.complete("hi", **options)
    assert sent == []

    with MeterScope(config(holds * 1.1)):
        await llm.complete("hi", **options)
    assert len(sent) == 1


@pytest.mark.parametrize("config", [_strict, _shared])
async def test_a_request_without_an_output_limit_is_refused_and_says_why(config: Any) -> None:
    llm, sent = _offline(MULTI_AGENT)

    with (
        MeterScope(config(100.0)),
        pytest.raises(AdmissionDenied, match="no output token limit"),
    ):
        await llm.complete("hi")

    assert sent == []


async def test_without_a_hold_it_still_runs() -> None:
    llm, sent = _offline(MULTI_AGENT)

    with MeterScope(RunConfig(controller=BudgetController(BudgetPolicy(max_cost=1.0)))):
        await llm.complete("hi")

    assert len(sent) == 1


def _facts(limit: int | None) -> OperationRequest:
    return OperationRequest(
        kind="llm", parent_span_id="run", model="m", declared_max_output_tokens=limit
    )


def test_an_output_with_no_limit_has_no_worst_case_unless_it_is_free() -> None:
    priced, free = PricingRegistry(), PricingRegistry()
    priced.register("m", ModelPricing(input=1.0, output=2.0))
    free.register("m", ModelPricing())

    assert worst_case(_facts(None), priced) is None
    held = worst_case(_facts(None), free)
    assert held is not None and held.cost == Money.zero()


@pytest.mark.parametrize("limits", [{"max_output_tokens": 100}, {"max_total_tokens": 100}])
def test_a_strict_token_cap_refuses_a_free_model_with_no_limit(limits: dict[str, int]) -> None:
    free = PricingRegistry()
    free.register("m", ModelPricing())
    from ai_arch_toolkit.core import MeterSnapshot
    from ai_arch_toolkit.toolkit.budget import HeuristicEstimator

    controller = BudgetController(
        BudgetPolicy(reserve="strict", **limits),  # type: ignore[arg-type]
        estimator=HeuristicEstimator(free),
    )

    assert not controller.admit(MeterSnapshot(), _facts(None)).admitted
    assert controller.admit(MeterSnapshot(), _facts(100)).admitted
