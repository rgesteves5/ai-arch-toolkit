# Examples

Forty-nine runnable scripts that walk through the main public surfaces in the
toolkit, from a one-line completion to budgets and metering. Pick a
number and run it from the repository. Most are one file; 12, 39, 40, 42, 43
and 44 are about files, and read some that are beside them.

## Run an example

```bash
uv sync --extra dev                              # installs every provider
set -a && source .env && set +a                  # load API keys (see .env.example)
uv run python examples/01_hello_world.py
```

Many examples default to inexpensive models (`gpt-4.1-mini`,
`claude-haiku-4-5`, etc.), but provider prices and model availability change.
Check provider pricing before running the full set.

API keys: as written, the examples call OpenAI and Anthropic (`OPENAI_API_KEY`,
`ANTHROPIC_API_KEY`). Example 49 runs a local model and needs only
`BRAVE_SEARCH_API_KEY` or `TAVILY_API_KEY`. `.env.example` names the keys of the other providers, for when
you change the model. Pure-Python examples (no LLM call) work without any key.

## By topic

### 🟢 Start here — core LLM

The shortest path from zero to a working call, plus the basic building blocks.

| # | File | What it shows | Key |
|---|------|---------------|-----|
| 01 | [`01_hello_world.py`](01_hello_world.py) | One completion, inspect text and usage | OpenAI |
| 02 | [`02_multi_turn_conversation.py`](02_multi_turn_conversation.py) | Conversation history with `user()` and `Response.to_message()` | Anthropic |
| 03 | [`03_streaming.py`](03_streaming.py) | `stream_sync()` and accessing `.response` after consumption | OpenAI |
| 04 | [`04_structured_output.py`](04_structured_output.py) | Strict JSON output via `OutputSchema`, read from `response.parsed` | OpenAI |
| 07 | [`07_thinking.py`](07_thinking.py) | Extended thinking with `thinking_budget` and `thinking_effort` (Claude) | Anthropic |
| 08 | [`08_async.py`](08_async.py) | `await llm.complete(...)` and concurrent calls | OpenAI |
| 11 | [`11_multimodal.py`](11_multimodal.py) | Image + text input | OpenAI |

### 📡 Streaming deep-dive

| # | File | What it shows | Key |
|---|------|---------------|-----|
| 20 | [`20_rich_streaming_events.py`](20_rich_streaming_events.py) | `stream_events()` — typed events for text, thinking, tool calls | OpenAI |
| 21 | [`21_stream_fallback.py`](21_stream_fallback.py) | Stream fallback across providers when the primary fails | Anthropic + OpenAI |

### 🔧 Tools

From hand-written tool dicts to the `@tool` decorator and the 100+ pre-built
toolkit tools.

| # | File | What it shows | Key |
|---|------|---------------|-----|
| 05 | [`05_tool_calling.py`](05_tool_calling.py) | Manual tool definition + `tool_result()` round-trip | Anthropic |
| 06 | [`06_tool_loop.py`](06_tool_loop.py) | `@tool` + `ToolGroup` + `run_tools_sync` loop | OpenAI |
| 24 | [`24_toolkit_tools_showcase.py`](24_toolkit_tools_showcase.py) | Calls a few pre-built tools directly (math, text, datetime, dictionary) and names some others | None |
| 25 | [`25_server_tools.py`](25_server_tools.py) | Provider-hosted `web_search()` | Anthropic |
| 49 | [`49_local_web_search.py`](49_local_web_search.py) | A local model (Ollama) searching the web with `brave_search` or `tavily_search`, metered under a budget | Brave or Tavily |

### 🛡️ Reliability

| # | File | What it shows | Key |
|---|------|---------------|-----|
| 22 | [`22_retry_config.py`](22_retry_config.py) | `RetryConfig` exponential backoff on transient errors | OpenAI |
| 23 | [`23_prompt_caching.py`](23_prompt_caching.py) | Anthropic prompt cache breakpoints + cache read/write token counts | Anthropic |
| 36 | [`36_fallback_chains_and_attempts.py`](36_fallback_chains_and_attempts.py) | Fallback chains with attempt tracking | OpenAI |

### 🤖 Agent flows

Eight numbered built-in agent architecture examples, plus streaming / multimodal /
structured output / middleware variants of ReAct and per-phase configuration (47).

| # | File | Pattern | Key |
|---|------|---------|-----|
| 09 | [`09_react_agent.py`](09_react_agent.py) | ReAct: thought → tool → observation loop | OpenAI |
| 10 | [`10_react_agent_streaming.py`](10_react_agent_streaming.py) | ReAct with `flow.iter_sync()` flow events | OpenAI |
| 12 | [`12_react_agent_multimodal.py`](12_react_agent_multimodal.py) | ReAct over image + text input | OpenAI |
| 13 | [`13_structured_output_agent.py`](13_structured_output_agent.py) | ReAct producing typed JSON via `OutputSchema` | OpenAI |
| 14 | [`14_middleware_agent.py`](14_middleware_agent.py) | Custom cost-logging middleware inside a flow | OpenAI |
| 15 | [`15_reflexion_agent.py`](15_reflexion_agent.py) | Reflexion: inner ReAct + evaluator + reflect retry | OpenAI |
| 16 | [`16_rewoo_agent.py`](16_rewoo_agent.py) | ReWOO: plan → execute → solve, three phases | OpenAI |
| 17 | [`17_plan_execute_agent.py`](17_plan_execute_agent.py) | Plan-Execute: numbered plan, per-step ReAct, solve | OpenAI |
| 18 | [`18_tot_agent.py`](18_tot_agent.py) | Tree of Thoughts (DFS / BFS search) | OpenAI |
| 19 | [`19_lats_agent.py`](19_lats_agent.py) | LATS — Language Agent Tree Search (MCTS) | OpenAI |
| 26 | [`26_self_discovery_agent.py`](26_self_discovery_agent.py) | Self-Discovery: select reasoning modules → adapt → solve | Anthropic |
| 27 | [`27_llm_compiler_agent.py`](27_llm_compiler_agent.py) | LLMCompiler: plan DAG → parallel execute → join | Anthropic |
| 47 | [`47_per_phase_agents.py`](47_per_phase_agents.py) | Per-phase models/prompts via `deps`+`knobs`, and declaratively via a manifest | Anthropic |
| 48 | [`48_generate_image.py`](48_generate_image.py) | `generate_image()` to draw and edit, and the hosted `image_generation()` tool in a turn | OpenAI |

> **Generate-Review flow** (`generate_review_flow`) is the ninth built-in agent
> architecture. It has no numbered example — see
> `tests/agents/flows/test_generate_review_flow.py` and `docs/flow-architecture.md`
> for usage.

### 🧠 Memory

`GraphStore`-backed agent memory, plus convenience tools/middleware.

| # | File | What it shows | Key |
|---|------|---------------|-----|
| 28 | [`28_memory_graph_basics.py`](28_memory_graph_basics.py) | `GraphStore`: nodes, edges, search, views, persistence | None |
| 29 | [`29_memory_middleware.py`](29_memory_middleware.py) | `MemoryMiddleware` — auto-retrieve + record around LLM calls | OpenAI |
| 30 | [`30_memory_agent_tools.py`](30_memory_agent_tools.py) | `memory_tools()` exposed to a ReAct flow | OpenAI |

### 🔁 Flow orchestration

The `Flow` primitives that the agent architectures are built on.

| # | File | What it shows | Key |
|---|------|---------------|-----|
| 31 | [`31_flow_basics.py`](31_flow_basics.py) | `Step` / `FlowStep` / `Flow` / `Result` + state artifacts | None |
| 32 | [`32_flow_streaming.py`](32_flow_streaming.py) | `flow.iter()` / `iter_sync()` and `FlowEvent` inspection | None |
| 33 | [`33_flow_with_llm.py`](33_flow_with_llm.py) | Flow steps calling an `LLM` with cost accumulation | OpenAI |

### 📚 Knowledge registry

Prompt-injectable reference data.

| # | File | What it shows | Key |
|---|------|---------------|-----|
| 34 | [`34_knowledge_registry.py`](34_knowledge_registry.py) | `KnowledgeRegistry`, categories, tags, legacy `as_context()` | None |
| 35 | [`35_knowledge_loaders.py`](35_knowledge_loaders.py) | `KnowledgeRegistry.load()` / `from_directory()` file and directory loaders built on Resources | None |

### 🧩 Structured prompts

Deterministic prompt composition and experiment provenance.

| # | File | What it shows | Key |
|---|------|---------------|-----|
| 38 | [`38_structured_prompts.py`](38_structured_prompts.py) | Literal `PromptSection`, stability, stable prefix, and fingerprints | None |
| 39 | [`39_prompt_files.py`](39_prompt_files.py) | File sources, JSON Pointer, and Markdown selectors | None |
| 40 | [`40_prompt_templates.py`](40_prompt_templates.py) | Explicit templates and typed variables | None |
| 41 | [`41_prompt_layouts.py`](41_prompt_layouts.py) | Text, Markdown, XML, JSON, boundary separators | None |
| 42 | [`42_prompt_manifest.py`](42_prompt_manifest.py) | Versioned YAML manifest loading and rendering | None |
| 43 | [`43_prompt_knowledge.py`](43_prompt_knowledge.py) | Resource-backed Knowledge prompt integration | None |
| 44 | [`44_custom_prompt_extension.py`](44_custom_prompt_extension.py) | Custom Resource codec | None |
| 45 | [`45_prompt_messages.py`](45_prompt_messages.py) | Ordered and multimodal Content messages | None |
| 46 | [`46_prompt_subsections.py`](46_prompt_subsections.py) | Nested sections: deeper Markdown headings, nested XML elements, subtree slices | None |

### 💰 Budgets & metering

Measure what a run costs, and cap it.

| # | File | What it shows | Key |
|---|------|---------------|-----|
| 37 | [`37_budgets_and_metering.py`](37_budgets_and_metering.py) | `result.meter`, `BudgetPolicy` (construction + per-run), `budget_scope`, event audit | OpenAI |

## Suggested reading order

For a guided tour of the framework, walk the examples in this order rather
than strict numerical order:

1. **Get a call working** — 01, 02, 03 (then 11 if you care about images).
2. **Add structure** — 04 (structured output), 07 (thinking), 08 (async).
3. **Bring in tools** — 06, then 24 and 25, and 49 for web search with a local model.
4. **Step up to agents** — 09, 10, 13, 14, then any of 15–19, 26, and 27 depending on
   the architecture you need; 47 shows per-phase model/prompt configuration and
   agent manifests.
5. **Memory** — 28 → 29 → 30.
6. **Compose your own flows** — 31, 32, 33.
7. **Prompts and context** — 38 → 39 → 40 → 41 → 42 → 43 → 45 → 46 (then 44 for extensions).
8. **Reliability** — 22, 23, 36.
9. **Budgets & cost** — 37 (measure a run, then cap it).
