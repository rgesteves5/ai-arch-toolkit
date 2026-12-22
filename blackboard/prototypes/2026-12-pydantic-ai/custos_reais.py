"""O mesmo agente, com chamadas reais e baratas, nas duas bibliotecas.

Cada execução tem um limite de $0,02. A xAI diz quanto cobrou por cada chamada, por isso serve de
prova: o mesmo uso é posto a preço pelas duas tabelas e comparado com esse valor.
"""

from __future__ import annotations

import asyncio
import os
import sys
from decimal import Decimal

os.environ |= {"PYDANTIC_AI_NO_BANNER": "1", "PYDANTIC_AI_NO_VERSION_CHECK": "1"}

import genai_prices
from pydantic_ai import Agent as PydanticAgent
from pydantic_ai import UsageLimits

from ai_arch_toolkit import LLM, BudgetPolicy, ToolGroup, Usage, pricing
from ai_arch_toolkit.core import tool
from ai_arch_toolkit.toolkit.agents import Agent, ReasoningSpec

MODELS = {
    "gpt-6-luna": ("openai-responses:gpt-6-luna", "openai"),
    "gpt-4.1-mini": ("openai-responses:gpt-4.1-mini", "openai"),
    "gemini-3.5-flash-lite": ("google:gemini-3.5-flash-lite", "google"),
    "claude-haiku-5-5": ("anthropic:claude-haiku-5-5", "anthropic"),
    "grok-4.5": ("xai:grok-4.5", "x-ai"),
}
SYSTEM = "Usa a ferramenta get_weather para cada cidade. Responde numa frase curta em português."
LONG = SYSTEM + "\n" + "\n".join(f"Regra {n}: sê breve, claro e exacto." for n in range(400))
TASK = "Compara o tempo em Lisboa e no Porto."
CAP = 0.02


def get_weather(city: str) -> str:
    """Current weather of one city.

    Args:
        city: City name.
    """
    return {"Lisboa": "21 graus, céu limpo", "Porto": "16 graus, chuva"}.get(city, "sem dados")


def their_price(model: str, provider: str, usage: Usage) -> Decimal:
    """Price the toolkit's usage, which counts cached tokens apart, with Pydantic's table."""
    cached = usage.cache_read_tokens + usage.cache_write_tokens
    counted = genai_prices.Usage(
        input_tokens=usage.input_tokens + cached,
        cache_read_tokens=usage.cache_read_tokens,
        cache_write_tokens=usage.cache_write_tokens,
        output_tokens=usage.output_tokens,
    )
    return genai_prices.calc_price(counted, model, provider_id=provider).total_price


async def compare(model: str, system: str) -> None:
    pydantic_name, provider = MODELS[model]
    print(f"\n{model}, {'contexto longo' if system is LONG else 'contexto curto'}")

    llm = LLM(model, max_tokens=1500)
    spec = ReasoningSpec(system=system, max_iterations=4)
    policy = BudgetPolicy(max_cost=CAP, reserve="strict")
    ours = await Agent(spec, llm, ToolGroup(tool(get_weather))).run(TASK, budget_policy=policy)
    usage = ours.usage
    print(f"  toolkit   ${ours.cost:.6f} em {ours.report.llm_calls} chamadas | {usage}")
    print(f"            {ours.text or ours.errors}")
    table = pricing.estimate_cost(
        model,
        usage.input_tokens,
        usage.output_tokens,
        usage.cache_write_tokens,
        usage.cache_read_tokens,
    )
    print(f"            mesmo uso: tabela do toolkit ${table:.6f},", end=" ")
    print(f"tabela da Pydantic ${their_price(model, provider, usage):.6f}")

    agent = PydanticAgent(
        pydantic_name,
        system_prompt=system,
        tools=[get_weather],
        model_settings={"max_tokens": 1500},
    )
    limits = UsageLimits(cost_limit=Decimal(str(CAP)), request_limit=4)
    theirs = await agent.run(TASK, usage_limits=limits)
    spent = theirs.usage
    print(f"  Pydantic  ${spent.cost:.6f} em {spent.requests} chamadas | {spent}")
    print(f"            {theirs.output}")


async def main() -> None:
    for model in sys.argv[1:] or MODELS:
        for system in (SYSTEM, LONG):
            try:
                await compare(model, system)
            except Exception as exc:
                print(f"  falhou: {type(exc).__name__}: {str(exc)[:300]}")


if __name__ == "__main__":
    asyncio.run(main())
