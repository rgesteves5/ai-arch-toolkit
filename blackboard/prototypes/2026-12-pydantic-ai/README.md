# Protótipo · Pydantic AI como alternativa ao toolkit (2026-12-22)

O mesmo agente (uma pergunta, uma ferramenta `get_weather`) feito com o toolkit e com o Pydantic AI,
para comparar o custo que cada um diz e o que cada um faz quando o orçamento acaba. É evidência, não
código a importar.

Versões: `pydantic-ai-slim` 2.83.0, `pydantic-ai-harness` 0.83.0 (de onde vem o `SpendLimits`) e
`genai-prices` 0.4.0. Não entram no `pyproject.toml`: correm num ambiente à parte.

```bash
uv venv -p 3.13 /tmp/pydantic-proto
uv pip install -p /tmp/pydantic-proto/bin/python -e ".[openai,anthropic,xai,gemini]" \
    "pydantic-ai-slim[openai,anthropic,xai,google]==2.83.0" "pydantic-ai-harness==0.83.0"
/tmp/pydantic-proto/bin/python blackboard/prototypes/2026-12-pydantic-ai/limites.py
```

| Ficheiro | Para quê |
|---|---|
| `limites.py` | Cinco cenários de orçamento contra um servidor local. Não gasta dinheiro. |
| `custos_reais.py` | O mesmo agente com chamadas reais, com um limite de $0,02 por execução. Precisa das chaves do `.env`; aceita os modelos como argumentos. |
| `fake_openai.py` | O servidor local, que conta os pedidos que recebe. |

## Limites (cada chamada custa $0,03)

| Cenário | Toolkit | Pydantic AI |
|---|---|---|
| Limite de $0,05, agente que nunca pára | $0,06; estrito: $0,03 | $0,06 |
| Dez execuções em paralelo, tecto comum de $0,10 | $0,09 | $0,30, nenhuma recusada |
| Duas falhas 500 e depois uma resposta, a repetir | $0,03, no máximo $0,09 | $0,03, sem referir as falhas |
| Modelo sem preço, limite de $0,05 | 0 pedidos | `cost_limit`: 50 pedidos ($1,50), parou pelo limite de pedidos; `SpendLimits(on_unpriced="raise")`: 1 pedido |
| Só a primeira chamada tem preço, limite de $0,05 | não testado | `cost_limit`: $0,18 servidos, diz $0,03; `SpendLimits(on_unpriced="raise")`: $0,06 |

No quarto cenário, o `CostNotFoundWarning` só aparece quando a execução acaba sem erro.

## Custos reais

Para o mesmo uso, as duas tabelas deram o mesmo valor em `gpt-6-luna`, `gpt-4.1-mini` e
`gemini-3.5-flash-lite`, com contexto curto e longo. A excepção era a escrita na cache dos GPT-6, que o
toolkit não lia; foi corrigido no mesmo dia (ver `FINDINGS.md`, 2026-12-22).

Por testar: Anthropic e xAI (contas sem crédito nesse dia), o `SpendLimits` com Redis ou PostgreSQL e
streaming.
