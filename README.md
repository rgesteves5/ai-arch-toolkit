# ai-arch-toolkit

[![CI](https://github.com/rgesteves5/ai-arch-toolkit/actions/workflows/ci.yml/badge.svg)](https://github.com/rgesteves5/ai-arch-toolkit/actions/workflows/ci.yml)
[![Python 3.13.4+](https://img.shields.io/badge/python-3.13.4%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

A lightweight, unified LLM client for Anthropic, OpenAI, Gemini, xAI, and Meta — plus
Flow orchestration, nine built-in agent architectures, a typed graph layer with
agent memory, file-backed prompt templates, knowledge loading, moderation, and cost control
(per-step metering, budgets enforced before each call). Zero core dependencies; bring your own
provider SDK.

## Why

- **One client, every provider.** `LLM("claude-…")`, `LLM("gpt-…")`, `LLM("gemini-…")`, `LLM("grok-…")`, `LLM("muse-spark-…")` — same call surface, automatic routing.
- **Local models.** Point at Ollama, LM Studio, or vLLM with `base_url=` — arbitrary model tags, no API key needed on localhost, real-time reasoning events.
- **Async-first, with sync wrappers.** Most coroutines have a `_sync` twin (`complete_sync`, `run_sync`, …); `GraphStore` and the memory views are async-only.
- **Agent architectures as building blocks.** ReAct, Reflexion, ReWOO, Plan-Execute, Tree of Thoughts, LATS, Self-Discovery, LLM Compiler, and Generate-Review — as declarative `Agent` strategies or standalone `Flow` factories.
- **Cost you can see and cap.** Every call is priced, and every agent or flow run is metered down to each step. A `BudgetPolicy` (USD, tokens, calls, wall time) is checked before each call is sent, with a strict mode that holds each call's worst case. Failed calls the provider may have billed, paid tools, and parallel runs sharing one ceiling all count. See [Cost control](docs/cost-control.md).
- **No mandatory deps.** Install only the provider SDKs you actually use.

## Install

Install directly from this repository:

```bash
uv add "git+https://github.com/rgesteves5/ai-arch-toolkit.git#egg=ai-arch-toolkit[openai]"
# or substitute another extra: [anthropic], [gemini], [xai], [meta], or [all]
```

With pip, use the direct-URL form:
`pip install "ai-arch-toolkit[openai] @ git+https://github.com/rgesteves5/ai-arch-toolkit.git"`.
Extras:

| Extra       | Pulls in                                              |
| ----------- | ----------------------------------------------------- |
| `anthropic` | `anthropic>=2.0,<3`                                   |
| `openai`    | `openai>=3.41,<4`                                     |
| `gemini`    | `google-genai>=3.3,<4`                                |
| `xai`       | `xai-sdk>=1.19,<2`                                    |
| `meta`      | `openai>=3.41,<4` (Meta ships no SDK of its own)      |
| `graph`     | `networkx>=3.0` (required by graph + memory backends) |
| `tokens`    | `tiktoken>=0.11` (local token counting)               |
| `yaml`      | `pyyaml>=6.0.2` (YAML knowledge/config loaders)       |
| `templates` | `jinja2>=3.1` (optional Jinja prompt templates)       |
| `prompts`   | YAML, Jinja, and JSON Schema prompt support            |
| `youtube`   | `youtube-transcript-api>=1.2.4`                       |
| `truststore` | `truststore>=0.10`: the tools verify TLS with the system's certificate store |
| `all`       | Every extra above                                     |
| `app`       | Reflex app support plus `graph,yaml`                  |
| `bench`     | Inspect AI benchmark tooling                          |
| `docs`      | MkDocs and pdoc                                       |
| `telemetry` | OpenTelemetry API                                     |
| `dev`       | Local test, lint, type-check, and provider deps       |

API keys are read from `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GOOGLE_API_KEY`
(or `GEMINI_API_KEY`), `XAI_API_KEY`, or `MODEL_API_KEY` (Meta) — copy `.env.example` to `.env` and
`set -a && source .env && set +a` (or use a tool like `direnv`). If both Gemini
keys are set, `GOOGLE_API_KEY` wins.

## Quick start

### One completion

```python
from ai_arch_toolkit import LLM

llm = LLM("gpt-4.1-mini")
response = llm.complete_sync("What is the capital of France? Reply in one sentence.")

print(response.text)
print(f"Tokens — in: {response.usage.input_tokens}, out: {response.usage.output_tokens}")
print(f"Cost: ${response.cost:.6f}")
```

### Streaming

```python
from ai_arch_toolkit import LLM

llm = LLM("gpt-4.1-mini")
stream = llm.stream_sync("Explain photosynthesis in three sentences.")

for chunk in stream:
    print(chunk, end="", flush=True)

# After the stream is consumed, the full Response is available:
print(f"\nCost: ${stream.response.cost:.6f}")
```

### Tools with `@tool` and `ToolGroup`

Tools should expose explicit, typed operations. Avoid executing arbitrary code
from user or model input; prefer narrow functions with clear parameters.

```python
from ai_arch_toolkit import LLM, run_tools_sync
from ai_arch_toolkit.core import ToolGroup, tool


@tool
def multiply(a: float, b: float) -> str:
    """Multiply two numbers.

    Args:
        a: First number.
        b: Second number.
    """
    return str(a * b)


tools = ToolGroup(multiply)
llm = LLM("gpt-4.1-mini")
messages = [{"role": "user", "content": "What is 42 * 17?"}]

response = llm.complete_sync(messages, tools=tools)
while response.has_tool_calls:
    messages.append(response.to_message())
    messages.extend(run_tools_sync(response, tools))
    response = llm.complete_sync(messages, tools=tools)

print(response.text)
```

### An agent from a spec (recommended)

`Agent` binds a declarative `ReasoningSpec` (built in code or from plain config
data) to an `LLM` and tools, compiles it to a `Flow` once, and returns a
structured result.

```python
from ai_arch_toolkit import LLM, ToolGroup
from ai_arch_toolkit.toolkit.agents import Agent, ReasoningSpec
from ai_arch_toolkit.toolkit.tools import geocode, get_weather

llm = LLM("gpt-4.1-mini")
agent = Agent(ReasoningSpec(strategy="react"), llm, ToolGroup(get_weather, geocode))
result = agent.run_sync("Weather and coordinates of Tokyo?")

print(result.text)
print(f"Cost: ${result.cost:.4f}")
```

Ten built-in strategies (`react`, `completion`, `rewoo`, `plan_execute`, `tot`,
`lats`, `reflexion`, `self_discovery`, `llm_compiler`, `generate_review`), or
register your own — see the end-to-end guide
[`docs/configuring-agents.md`](docs/configuring-agents.md) and the reference
[`docs/agents.md`](docs/agents.md).

### Cap what a run may spend

Every run is metered. Attach a budget to enforce caps as well: the meter checks each call before it
is sent, and the run stops cleanly at the cap.

```python
from ai_arch_toolkit import BudgetPolicy

result = agent.run_sync(
    "Weather and coordinates of Tokyo?",
    budget_policy=BudgetPolicy(max_cost=0.05, max_llm_calls=10, reserve="strict"),
)

report = result.report
print(f"${report.cost:.4f} in {report.llm_calls} calls · stopped by: {report.breached or 'nothing'}")
for step in result.flow_result.trace.steps:  # what each step spent
    if step.metered is not None:
        print(f"  {step.name}: ${step.metered.cost.to_float():.4f}")
```

`reserve="strict"` holds each call's worst case before sending it, so calls running in parallel
can't pass `max_cost` together. Without it, a cost cap is soft: the call that crosses it completes.
For shared ceilings across runs, per-step caps, how failed calls are priced, and audit sinks, see
[`docs/cost-control.md`](docs/cost-control.md).

### The same agent, one level down

Every strategy compiles to a `Flow` you can also build and drive yourself:

```python
from ai_arch_toolkit import LLM, State, ToolGroup
from ai_arch_toolkit.toolkit.agents import react_flow, react_initial_state
from ai_arch_toolkit.toolkit.tools import geocode, get_weather

llm = LLM("gpt-4.1-mini")
flow = react_flow(llm, ToolGroup(get_weather, geocode), max_iterations=5)
state = State(operational=react_initial_state("Weather and coordinates of Tokyo?"))
result = flow.run_sync(state)

print(state["response"].text)
print(f"Steps: {len(result.trace.steps)} · Cost: ${result.total_cost:.4f}")
```

### A prompt from reusable files

```python
from ai_arch_toolkit import load_prompt

template = load_prompt("prompts/story-writer.prompt.yaml")
rendered = template.render(genre="mystery", task="Write chapter one")

response = llm.complete_sync("Begin.", system=rendered.text)
```

Prompt manifests can load TXT, Markdown, JSON, YAML, and TOML fragments and render them as
plain text, Markdown, XML, or JSON. Validate them locally with
`ai-arch prompt validate <file>` before calling a model.

## Provider × feature matrix

|                       | Anthropic | OpenAI | Gemini | xAI | Meta |
| --------------------- | :-------: | :----: | :----: | :-: | :--: |
| Sync + async          | ✅        | ✅     | ✅     | ✅  | ✅   |
| Streaming             | ✅        | ✅     | ✅     | ✅  | ✅   |
| Rich stream events    | ✅        | ✅     | ✅     | ✅  | ✅   |
| Tool / function call  | ✅        | ✅     | ✅     | ✅  | ✅ auto only |
| Structured output     | ✅ native | ✅     | ✅     | ✅  | ✅   |
| Multimodal (image)    | ✅        | ✅     | ✅     | ✅ JPEG, PNG | ✅   |
| Documents (PDF, etc.) | ✅        | ✅     | ✅     | —   | ✅   |
| Prompt caching        | ✅        | ✅ automatic | ✅ automatic | ✅ automatic | ✅ automatic |
| Extended thinking     | ✅ adaptive or budget | ✅ effort + summaries | ✅ level or budget | ✅ effort | ✅ effort + summaries |
| Server-hosted tools   | ✅ code+web | ✅ web + image | ✅ code+web | —   | ✅ web |
| Image generation      | —           | ✅ gpt-image + in-turn | ✅ image models | ✅ grok-imagine | ✅ muse-image |
| Batch API             | ✅        | ✅     | —      | —   | —    |

## Agent architectures

Each factory, imported from `ai_arch_toolkit.toolkit.agents`, returns a `Flow` and has a matching
`*_initial_state(task)` helper.
Each is also a named `Agent` strategy; `completion` (a single LLM call, no tool
loop) is registered as a tenth strategy with no standalone factory.

| Factory                 | Pattern                                                  |
| ----------------------- | -------------------------------------------------------- |
| `react_flow()`          | Cyclic LLM → tool execution loop                         |
| `reflexion_flow()`      | Inner ReAct with evaluate + reflect retry                |
| `rewoo_flow()`          | Plan with `#E{n}` placeholders → execute → solve         |
| `plan_execute_flow()`   | Numbered plan → per-step ReAct → solve                   |
| `tot_flow()`            | Tree of Thoughts with DFS/BFS search                     |
| `lats_flow()`           | Language Agent Tree Search (MCTS)                        |
| `self_discovery_flow()` | Select reasoning modules → adapt → operationalize → solve|
| `llm_compiler_flow()`   | Plan DAG → parallel execute → join                       |
| `generate_review_flow()`| Generator → reviewer retry loop, with optional tools     |

## Tour of the package

```
ai_arch_toolkit/
├── core/        Stateless async-first foundation — LLM, providers, tools,
│                graph, retry, middleware, pricing, metering, moderation.
│                Zero dependencies and zero opinions; never imports toolkit/.
├── toolkit/     Convenience layer built on core/ — Agent + ReasoningSpec,
│                Flow orchestration, 9 agent flow factories, budget helpers,
│                pre-built tools, graph-backed memory, structured prompts,
│                resources, knowledge registry, moderation
└── nanope/      Nano projects that show the framework in use — not part of the
                 public API, no stability guarantees
```

For a deeper read, see [`docs/framework-overview.md`](docs/framework-overview.md)
and the 47 runnable scripts under [`examples/`](examples/).

## Documentation

```bash
uv sync --extra dev --extra docs
uv run mkdocs serve            # http://localhost:8000
uv run pdoc ai_arch_toolkit -o site/api
```

Browse `docs/` for guides, or jump straight to:

- [`docs/getting-started.md`](docs/getting-started.md)
- [`docs/configuring-agents.md`](docs/configuring-agents.md) — how agents, configs, and prompts fit together
- [`docs/cost-control.md`](docs/cost-control.md) — see, cap, and audit what runs spend
- [`docs/agents.md`](docs/agents.md)
- [`docs/prompts.md`](docs/prompts.md)
- [`docs/context-model.md`](docs/context-model.md)
- [`docs/resources.md`](docs/resources.md)
- [`docs/framework-overview.md`](docs/framework-overview.md)
- [`docs/flow-architecture.md`](docs/flow-architecture.md)
- [`docs/graph.md`](docs/graph.md)
- [`docs/model-catalog.md`](docs/model-catalog.md) — each model's limits and capabilities through the toolkit, with sources
- [`docs/model-compatibility.md`](docs/model-compatibility.md)
- [`CHANGELOG.md`](CHANGELOG.md) — what's new

## Development

```bash
git clone https://github.com/rgesteves5/ai-arch-toolkit.git
cd ai-arch-toolkit
uv sync --extra dev
uv run pre-commit install
uv run pytest
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for how to add a provider, ship a new
tool, or contribute an agent flow.

## License

MIT — see [LICENSE](LICENSE).
