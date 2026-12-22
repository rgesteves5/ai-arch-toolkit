"""Os mesmos cenários de orçamento nas duas bibliotecas, contra um servidor local (sem custo).

Cada chamada servida custa exactamente $0,03: 3750 tokens de saída do gpt-4.1 a $8 por milhão.
"""

from __future__ import annotations

import asyncio
import logging
import os
import warnings
from collections.abc import Awaitable, Callable
from decimal import Decimal
from typing import Any

os.environ |= {"PYDANTIC_AI_NO_BANNER": "1", "PYDANTIC_AI_NO_VERSION_CHECK": "1"}

from fake_openai import Script, fake_openai, reply
from pydantic_ai import Agent as PydanticAgent
from pydantic_ai import UsageLimits
from pydantic_ai.models.fallback import FallbackModel
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.usage import RunUsage
from pydantic_ai_harness import SpendLimits
from pydantic_ai_harness.spend_limits import Budget

from ai_arch_toolkit import LLM, BudgetPolicy, RunConfig, ToolGroup
from ai_arch_toolkit.core import tool
from ai_arch_toolkit.toolkit.agents import Agent, ReasoningSpec
from ai_arch_toolkit.toolkit.budget import SharedBudget

MODEL = "gpt-4.1"
OUTPUT = 3750
CALL_COST = 0.03
TASK = "Que tempo faz em Lisboa?"


def get_weather(city: str) -> str:
    """Weather of a city.

    Args:
        city: City name.
    """
    return f"{city}: 21 graus, céu limpo"


def loops(_: int, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    """A model that never stops asking for the tool."""
    return reply(body["model"], tool="get_weather", output_tokens=OUTPUT)


def answers(_: int, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    return reply(body["model"], output_tokens=OUTPUT)


def fails_twice(n: int, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    if n <= 2:
        return 500, {"error": {"message": "boom", "type": "server_error"}}
    return answers(n, body)


# ── The same agent, once per library ──


def ours(url: str, model: str = MODEL, *, retry: bool = False) -> Agent:
    llm = LLM(model, base_url=url, provider="openai", max_tokens=OUTPUT, retry=retry)
    return Agent(ReasoningSpec(max_iterations=6), llm, ToolGroup(tool(get_weather)))


def openai_model(url: str, model: str = MODEL) -> OpenAIChatModel:
    provider = OpenAIProvider(base_url=url, api_key="local")
    return OpenAIChatModel(model, provider=provider, settings={"max_tokens": OUTPUT})


def theirs(url: str, model: Any = None, **options: Any) -> PydanticAgent:
    return PydanticAgent(model or openai_model(url), tools=[get_weather], **options)


async def run_ours(agent: Agent, **options: Any) -> str:
    try:
        result = await agent.run(TASK, **options)
    except Exception as exc:
        return f"{type(exc).__name__}: {str(exc)[:110]}"
    report = result.report
    bound = "" if report.cost_at_most == report.cost else f", no máximo ${report.cost_at_most}"
    end = result.errors[0][:80] if result.errors else "acabou sem erro"
    return f"diz ${report.cost:.4f}{bound}; {end}"


async def run_theirs(agent: PydanticAgent, **options: Any) -> str:
    usage = RunUsage()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        warnings.simplefilter("ignore", ResourceWarning)
        try:
            await agent.run(TASK, usage=usage, **options)
            end = "acabou sem erro"
        except Exception as exc:
            end = f"{type(exc).__name__}: {str(exc)[:80]}"
    notes = sorted({w.category.__name__ for w in caught})
    return f"diz ${usage.cost}; {end}" + (f"; avisos {notes}" if notes else "")


async def case(
    label: str, script: Script, run: Callable[[str], Awaitable[str]], *, delay: float = 0.0
) -> None:
    with fake_openai(script, delay=delay) as served:
        said = await run(served.url)
    spent = served.completed * CALL_COST
    print(f"  {label:<34} {served.requests} pedidos, servidos ${spent:.2f} | {said}")


async def main() -> None:
    print("\n1. Limite de $0,05 num agente que nunca pára")
    default = BudgetPolicy(max_cost=0.05)
    strict = BudgetPolicy(max_cost=0.05, reserve="strict")
    cap = UsageLimits(cost_limit=Decimal("0.05"))
    per_run = [Budget(usd=Decimal("0.05"), window="run")]
    await case("toolkit, normal", loops, lambda u: run_ours(ours(u), budget_policy=default))
    await case("toolkit, estrito", loops, lambda u: run_ours(ours(u), budget_policy=strict))
    await case("Pydantic, cost_limit", loops, lambda u: run_theirs(theirs(u), usage_limits=cap))
    await case(
        "Pydantic, SpendLimits",
        loops,
        lambda u: run_theirs(theirs(u, capabilities=[SpendLimits(budgets=per_run)])),
    )

    print("\n2. Dez execuções em paralelo com um tecto comum de $0,10")

    async def ten_ours(url: str) -> str:
        shared = SharedBudget(BudgetPolicy(max_cost=0.10))
        agent = ours(url)
        await asyncio.gather(
            *(agent.run(TASK, config=RunConfig(shared=shared)) for _ in range(10)),
            return_exceptions=True,
        )
        return f"diz ${shared.report().cost:.4f}"

    async def ten_theirs(url: str) -> str:
        limits = SpendLimits(budgets=[Budget(usd=Decimal("0.10"), window="day")])
        agent = theirs(url, capabilities=[limits])
        runs = await asyncio.gather(*(agent.run(TASK) for _ in range(10)), return_exceptions=True)
        [status] = await limits.status()
        refused = sum(isinstance(r, Exception) for r in runs)
        return f"diz ${status.spent.usd}; {refused} recusadas"

    await case("toolkit, SharedBudget", answers, ten_ours, delay=0.3)
    await case("Pydantic, SpendLimits", answers, ten_theirs, delay=0.3)

    print("\n3. Duas falhas 500 antes da resposta")
    await case("toolkit, de origem", fails_twice, lambda u: run_ours(ours(u)))
    await case("toolkit, a repetir", fails_twice, lambda u: run_ours(ours(u, retry=True)))
    await case("Pydantic", fails_twice, lambda u: run_theirs(theirs(u)))

    print("\n4. Modelo sem preço, com limite de $0,05")
    new = "gpt-99-nova"
    raising = SpendLimits(budgets=per_run, on_unpriced="raise")
    await case("toolkit", loops, lambda u: run_ours(ours(u, new), budget_policy=default))
    await case(
        "Pydantic, cost_limit",
        loops,
        lambda u: run_theirs(theirs(u, openai_model(u, new)), usage_limits=cap),
    )
    await case(
        "Pydantic, SpendLimits com erro",
        loops,
        lambda u: run_theirs(theirs(u, openai_model(u, new), capabilities=[raising])),
    )

    await case(
        "Pydantic, cost_limit, acaba bem",
        answers,
        lambda u: run_theirs(theirs(u, openai_model(u, new)), usage_limits=cap),
    )

    print("\n5. Só a primeira chamada tem preço (o modelo principal falha e passa ao substituto)")

    def switches(n: int, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        if n > 1 and body["model"] == MODEL:
            return 400, {"error": {"message": "indisponível", "type": "invalid_request_error"}}
        return loops(n, body)

    def with_fallback(url: str) -> FallbackModel:
        return FallbackModel(openai_model(url), openai_model(url, new))

    await case(
        "Pydantic, cost_limit",
        switches,
        lambda u: run_theirs(
            theirs(u, with_fallback(u)),
            usage_limits=UsageLimits(cost_limit=Decimal("0.05"), request_limit=6),
        ),
    )
    await case(
        "Pydantic, SpendLimits com erro",
        switches,
        lambda u: run_theirs(theirs(u, with_fallback(u), capabilities=[raising])),
    )


if __name__ == "__main__":
    logging.disable(logging.WARNING)
    asyncio.run(main())
