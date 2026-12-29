# Framework Overview

This document summarizes the **ai-arch-toolkit** package: its structure, features, and capabilities.

## What It Is

**ai-arch-toolkit** is a Python 3.13.4+ library that provides:

1. A **unified async-first LLM facade** across multiple providers
2. **Middleware** with before/after hooks for caching, cost tracking, guardrails
3. A **tool layer** (`@tool` decorator + `ToolGroup`) for LLM function calling
4. A **Flow orchestration system** — composable Steps, Policies, Traces, and Scopes
5. **Built-in agent flow factories** built on the same core primitives, and the `Agent`/`ReasoningSpec` facade over them
6. **Pre-built safe tools** plus explicit opt-in dangerous tools for files, shell, Python, and arbitrary URL fetching
7. A **general-purpose graph layer** (`Graph`, `Node[T]`, `Edge`, algorithms)
8. **Graph-backed memory** for agents (search, views, middleware, presets)
9. **Resources** for reusable file loading, parsing, selection, and provenance
10. **Knowledge registry** for categorized prompt-injectable reference data
11. **Structured prompts** with files, templates, layouts, manifests, and exact fingerprints
12. **Moderation helpers** for classifier-style guardrails and middleware
13. **Metering and budgets** — a neutral meter in core, run-wide caps (`BudgetPolicy`) in the toolkit

Most of the public API is re-exported from the top level; the subpackages export their own
parts (the agent-file functions only from `ai_arch_toolkit.toolkit.agents`):

```python
from ai_arch_toolkit import LLM, Agent, ReasoningSpec, ToolGroup, tool
from ai_arch_toolkit.core import State, Step, Result, Policy
from ai_arch_toolkit.toolkit.flow import Flow, FlowStep, Scope
from ai_arch_toolkit.toolkit.agents.flows import react_flow, react_initial_state
```

---

## 1. Core Layer (`core/`)

Stateless, async-first foundation. All new code should build on this.

### LLM Facade

- **`LLM`** (`_llm.py`) — user-facing facade. Async: `complete()`, `stream()`, `stream_events()`, and `generate_image()` for image models ([Image Generation](images.md)). Sync wrappers: `complete_sync()`, `stream_sync()`, `stream_events_sync()`, `generate_image_sync()`.
- Accepts a string or a list of messages whose content is `Content` (str or multimodal parts). Stream methods support fallback + middleware.
- Model prefix routes to the correct provider automatically.

### Providers

- **`BaseProvider`** ABC → `AnthropicProvider`, `OpenAIProvider`, `OpenAICompatibleProvider`, `XAIProvider`, `GeminiProvider`, `MetaProvider`; `OpenAIProvider` and `MetaProvider` are two profiles over a shared Responses API core (`_responses.py`)
- Factory: `create_provider()` routes by model prefix (`claude-` → Anthropic, `gpt-`/`chat-`/`chatgpt-image-`/`o1-`/`o3-`/`o4-` and the bare `o1`/`o3`/`o4` → OpenAI, `grok-` → xAI, `gemini-` → Gemini, `muse-spark-`/`muse-wonder-`/`muse-ember-`/`muse-image-` → Meta); an unknown model with `base_url=` falls back to the OpenAI-compatible adapter (Ollama, LM Studio, vLLM). Within OpenAI the host decides the API: OpenAI's own host (no `base_url`, or `api.openai.com`) goes through the Responses API, any other `base_url` through Chat Completions, with no OpenAI model rule

```python
from ai_arch_toolkit import LLM

llm = LLM("claude-sonnet-5")  # Anthropic
llm = LLM("gpt-4o")                    # OpenAI
llm = LLM("gemini-3.7-flash")          # Gemini
llm = LLM("grok-4.3")                  # xAI
llm = LLM("muse-spark-1.3")            # Meta
```

### Content & Messages

- **`_content.py`**: Message constructors (`user()`, `assistant()`, `system()`, `tool_result()`) and multimodal types (`ImagePart`, `DocumentPart`, `CachePart`).
- `type Content = str | list[ContentPart]`

### Response Types

- **`_response.py`**: `Response`, `Usage`, `ToolCall`, `ToolCallDelta`, `ThinkingBlock`, `Citation`, `OutputSchema`, `StreamEvent`, `StreamResponse`, `RichStreamResponse` (and sync variants).

### Tools

- **`@tool`** decorator (`_tools/`): auto-generates JSON Schema from type hints + Google-style docstrings.
- **`ToolGroup`**: collection with `execute()` / `async_execute()`.
- **`infer_schema()`**, **`prepare_tools()`** for manual schema work.

### Flow Primitives

Core primitives for the Flow orchestration system:

| Module | Purpose |
|--------|---------|
| `_state.py` | `State`, `StateSnapshot`, `MergeStrategy` — 4-layer mutable container |
| `_step.py` | `Step`, `StepFn`, `Result` — named async functions with structured output |
| `_policy.py` | `Policy` — retry, timeout, confidence thresholds, cost limits |
| `_trace.py` | `Trace`, `StepTrace`, `PolicyDecision` — full execution records |
| `_step_engine.py` | `execute_step()` — single-step execution with policy enforcement |

### Other Core Modules

| Module | Purpose |
|--------|---------|
| `_middleware.py` | `Middleware` Protocol with `before`/`after` hooks, `Request` dataclass |
| `_moderation.py` | `Moderator`, `ModerationResult`, `ModerationError` |
| `_retry.py` | `RetryConfig` + `with_retry()` for exponential backoff |
| `_pricing.py` | `PricingRegistry` with `_default_pricing.toml`, `pricing` singleton |
| `_model_catalog.py` | `ModelCatalog` with `_default_catalog.toml` and each adapter's `model_facts`, `model_catalog` singleton ([Model Catalog](model-catalog.md)) |
| `_server_tools.py` | `ServerTool`, `code_execution()`, `web_search()`, `image_generation()` for provider-hosted tools |
| `_batch.py` | `BatchRequest`, `BatchResult` for batch API jobs |
| `_sync.py` | `_run_sync()` and `_stream_sync()` helpers used by LLM and agents |
| `_exceptions.py` | `ProviderError` and its subclasses: `RequestError`, `UnpricedModelError`, `APIError`, `RateLimitError`, `TransportError`, `ProviderTimeout`, `ResponseError` |
| `_metering/` | The neutral meter: `MeterScope`, `RunConfig`, `MeterSnapshot`, usage events, admission control |

### Graph Layer (`core/graph/`)

General-purpose graph with typed nodes, directed edges, and pluggable backends.

- **`Node[T]`** — generic node (`id`, `type`, `content: T`, `metadata`). Frozen dataclass.
- **`Edge`** — directed edge (`source`, `target`, `relation`, `weight`, `metadata`). Frozen dataclass.
- **`Graph`** — primary facade. Async-first with `_sync` wrappers. Type-indexed node lookup, persistence (`save`/`load`/`to_dict`/`from_dict`).
- **`GraphBackend`** protocol — storage interface (node/edge CRUD, neighbors, clear).
- **`GraphAlgorithms`** protocol — optional algorithms (BFS, DFS, shortest path, centrality, connected components, subgraph, find_all_paths, ancestors, descendants, ego_graph, PageRank).
- **`NetworkXBackend`** — default in-memory implementation, generic in its node type (requires `networkx`; exported lazily).

See [Graph Layer](graph.md) for full documentation.

---

## 2. Toolkit Layer (`toolkit/`)

Convenience utilities built on core/ primitives.

### Flow Orchestration (`toolkit/flow/`)

Composable orchestration framework built on core/ primitives. See [Flow Architecture](flow-architecture.md) for details.

- **`Flow`** — composes Steps into sequential, cyclic, or DAG execution graphs.
- **`FlowStep`** — wraps a Step with optional `when` conditions and `after`, `after_any` and
  `after_optional` dependencies.
- **`FlowResult`** — total cost, duration, usage, and full Trace.
- **`FlowEvent`** — streaming events (`flow_start`, `step_start`, `step_end` with the step's `step_trace`, `step_skipped`, `flow_end`, plus `retry`, `fallback`, `timeout`, `policy_decision`, and the `llm_event`s of the LLM calls in an iterated run).
- **`Scope`** — controls what keys a Step can see (include/exclude/transform/enrich).
- **`execute_flow()`** / **`iter_flow()`** — execution and streaming entry points.

Three execution modes (auto-detected):
- **Sequential**: steps run in order
- **Cyclic**: steps loop with `when` conditions (requires `max_iterations`)
- **DAG**: steps with dependencies (any of the three) run in parallel where possible

### Agent Flows (`toolkit/agents/flows/`)

Built-in agent flow factories implemented on top of `Flow`. See [Agents and Capabilities](agents-and-capabilities.md).

| Flow Factory | Architecture | Phases |
|-------------|-------------|--------|
| `react_flow()` | Thought → Action → Observation loop | single-phase |
| `reflexion_flow()` | ReAct with self-critique retry loop | attempt, evaluate, reflect |
| `rewoo_flow()` | Plan with `#E{n}` → Execute → Solve | plan, execute, solve |
| `plan_execute_flow()` | Numbered plan → per-step ReAct → Solve | plan_and_execute, solve |
| `tot_flow()` | Tree of Thoughts (DFS/BFS search) | search_step |
| `lats_flow()` | Language Agent Tree Search (MCTS + ReAct) | mcts_rollout |
| `self_discovery_flow()` | Select reasoning modules → Adapt → Solve | select, adapt, operationalize, solve |
| `llm_compiler_flow()` | Plan DAG → Parallel execute → Join | compile |
| `generate_review_flow()` | Generate → Review → Retry loop | generate, review |

Each factory has a companion `*_initial_state(task)` helper that creates the initial operational dict.

The recommended way to run these is the `Agent`/`ReasoningSpec` facade
([Agents](agents.md)), which adds per-strategy validation and per-phase
configuration: phase LLMs/tools as canonical deps (`planner_llm`,
`executor_tools`, …), phase prompts as knobs (`planner_system`, …), and the
same settings declared in file-backed agent manifests under `strategy.phases`.

### Structured Prompts (`toolkit/prompts/`)

- **`PromptSection`** — named prompt content with deterministic `order` and
  `static`/`session`/`request` stability.
- **`Prompt`** — immutable collection of fully resolved literal sections.
- **`PromptTemplate`** — reusable sources, typed variables, and explicit template engines.
- **`load_prompt()`** — loads versioned YAML/JSON/TOML manifests.
- **Layouts** — deterministic Text, Markdown, XML, and JSON serialization with section spans.
- **`render_prompt()`** — validates unique names and renders strictly by section order.
- **`validate_cache_layout()`** — optional strict validation for a cache-optimized
  `static → session → request` layout.
- **`RenderedPrompt`** — exact text, ordered sections, SHA-256 fingerprint, and static-prefix
  diagnostics.

Resources load and parse content; Knowledge catalogs reusable content; PromptTemplate resolves
sources and variables; Prompt controls final section order; layouts produce model-visible text.

### Resources (`toolkit/resources/`)

- **`Resource` / `ResourceRef`** — raw bytes, decoded text, parsed data, fingerprint, provenance.
- **`ResourceResolver`** — composable loaders and codecs for local/package resources.
- **Selectors** — JSON Pointer, Markdown headings, line ranges, named blocks.
- **Serializers** — text, JSON, YAML, and Markdown fragment rendering.
- **`ResourcePolicy`** — allowed roots, size limits, symlinks, and remote-access policy.

### Pre-built Tools (`toolkit/tools/`)

123 pre-built tools across 43 modules, stdlib-only except the three `youtube_*` tools, which
need the `youtube` extra. The default public namespace is safe-by-default; shell execution,
filesystem access, arbitrary URL fetching, and Python execution require explicit opt-in via
`ai_arch_toolkit.toolkit.tools.dangerous`. The per-tool list is in the
[Tools Catalog](tools-catalog.md).

| Domain | Modules |
|--------|---------|
| General & utility | `_datetime.py` (time zones, date math), `_math.py` (calculator, unit conversion), `_text.py` (regex search, text stats, base64), `_json.py` (JSON path extraction) |
| Weather, geo & places | `_weather.py`, `_air_quality.py` (Open-Meteo), `_geo.py` (geocoding, IP lookup, country info, distances, time zones), `_osm.py`, `_overpass.py` (OpenStreetMap) |
| Reference & knowledge | `_wiki.py` (any Wikimedia wiki: search, outline, read; Wiktionary), `_wikidata.py`, `_news.py` (Hacker News), `_gdelt.py`, `_youtube.py` (transcripts) |
| Scholarly & research | `_arxiv.py`, `_pubmed.py`, `_europe_pmc.py`, `_semantic_scholar.py`, `_crossref.py`, `_ror.py`, `_datacite.py`, `_open_library.py`, `_internet_archive.py` |
| Biomedical & chemistry | `_uniprot.py`, `_pdb.py`, `_chembl.py`, `_rxnorm_dailymed.py`, `_clinical_trials.py` |
| Earth, life & public data | `_gbif.py`, `_open_food_facts.py`, `_openfda_food.py`, `_foodon.py`, `_earthquake.py`, `_eonet.py`, `_world_bank.py`, `_who_gho.py`, `_eurostat.py`, `_nvd.py` |
| Web search | `_web_search.py` (Brave, Tavily; each needs a key and is billed) |
| `tools.dangerous` (opt-in) | `_filesystem.py`, `_shell.py`, `_python.py`, `_web.py`, and `csv_read` from `_json.py`: filesystem, shell, Python execution, arbitrary URL fetching; `_filesystem_policy.py` (`FilesystemPolicy`, `PathScopeGate`) and `_filesystem_write.py` (`filesystem_tools`: the reads and the writes bound to a policy's folders) |

All use `@tool` decorator from core/. One that cannot answer raises a typed `ToolFailure`, which the executor returns as a failed `ToolResult`.

### Runner

`_runner.py`: `run_tools()` / `run_tools_sync()` run the tool calls of one response, once, and return the result messages. The loop around them is yours, or `react_flow`'s.

### Memory (`toolkit/memory/`)

Graph-backed memory for LLM agents, built on `core/graph/`.

- **`GraphStore`** — built on the same facade base as `Graph`, with a memory-specific `Node` (adds `timestamp`, `source`, `confidence`, `access_count`, `last_accessed`, `embedding`), keyword/vector search, and access tracking. It and the views have `_sync` wrappers.
- **Views**: `TemporalView` (recent, since), `RelationalView` (neighbors, path), `PropertyView` (by_confidence, by_source, most_accessed), `SimilarityView` (vector search).
- **`MemoryMiddleware`** — auto-injects relevant memories into LLM context.
- **Presets**: `conversational()` and `cognitive()` for common configurations.
- **`memory_tools()`** — builds a `ToolGroup` of four `@tool` functions (`remember`, `recall`, `explore_memory`, `forget_memory`) for agent use.

### Knowledge (`toolkit/knowledge/`)

Sync in-memory registry for prompt-injectable reference data.

- **`KnowledgeRegistry`** — stores `KnowledgeEntry` items with category, tags, and format.
- Querying: `by_category()`, `by_tags()` (match_all or match_any).
- **`load()` / `from_directory()`** — register Resources with parsed data and provenance.
- **`as_context()`** and the original loaders remain compatibility helpers.

### Moderation (`toolkit/moderation/`)

Helpers for classifier-style safety checks and middleware integration.

- **`LLMModerator`** — uses an LLM to classify content against moderation instructions.
- **`OpenAIModerator`** — adapter over the OpenAI Moderation API.
- **`ModerationMiddleware`** — enforces moderation checks before or after LLM calls.

---

## 3. Project Layout

```
src/ai_arch_toolkit/
├── __init__.py          # Re-exports from core/ + toolkit/
├── _cli.py              # The ai-arch CLI (prompt and agent manifests)
├── core/                # Stateless async-first foundation
│   ├── _llm.py          # LLM facade
│   ├── _content.py      # Messages, multimodal types
│   ├── _response.py     # Response, Usage, ToolCall, streaming types
│   ├── _state.py        # State, StateSnapshot, MergeStrategy
│   ├── _step.py         # Step, StepFn, Result
│   ├── _policy.py       # Policy (retry, timeout, confidence, cost)
│   ├── _trace.py        # Trace, StepTrace, PolicyDecision
│   ├── _step_engine.py  # execute_step() — policy-enforced execution
│   ├── _providers/      # BaseProvider → Anthropic, OpenAI, OpenAI-compatible, xAI, Gemini, Meta
│   ├── _tools/          # @tool decorator, ToolGroup, schema inference
│   ├── _metering/       # The neutral meter: MeterScope, RunConfig, admission
│   ├── graph/           # General-purpose graph layer
│   │   ├── _types.py    # Node[T], Edge, NodeID, Direction
│   │   ├── _backends.py # GraphBackend, GraphAlgorithms protocols
│   │   ├── _facade.py   # The methods Graph and GraphStore share
│   │   ├── _store.py    # Graph facade
│   │   └── _networkx.py # NetworkXBackend (import-guarded)
│   ├── _middleware.py    # Middleware protocol
│   ├── _moderation.py   # Moderator protocol and result types
│   ├── _retry.py        # RetryConfig, exponential backoff
│   ├── _pricing.py      # Model pricing registry
│   ├── _model_catalog.py # Model limits and capabilities, with sources
│   ├── _server_tools.py # Provider-hosted tools
│   ├── _batch.py        # Batch API types
│   ├── _sync.py         # Async-to-sync bridging
│   └── _exceptions.py   # ProviderError and its subclasses
├── nanope/              # Showcase projects built on the toolkit
└── toolkit/             # Convenience utilities built on core/
    ├── agents/          # Agent, ReasoningSpec, strategy registry, agent manifests
    │   └── flows/       # Flow-based agent factories
    │       ├── _react.py
    │       ├── _reflexion.py
    │       ├── _rewoo.py
    │       ├── _plan_execute.py
    │       ├── _tot.py
    │       ├── _lats.py
    │       ├── _self_discovery.py
    │       ├── _llm_compiler.py
    │       └── _generate_review.py
    ├── flow/            # Flow orchestration
    │   ├── _scope.py    # Scope, apply_scope()
    │   ├── _flow.py     # Flow, FlowStep, FlowResult, FlowEvent
    │   └── _executor.py # execute_flow(), iter_flow()
    ├── budget/          # BudgetPolicy, BudgetController, BudgetReport, budget_scope
    ├── tools/           # Pre-built tools
    ├── memory/          # Graph-backed memory (GraphStore, views, search)
    ├── resources/       # Resource loading, codecs, selectors, serializers
    ├── knowledge/       # Knowledge registry built on Resources
    ├── prompts/         # Templates, manifests, layouts, rendering
    ├── moderation/      # LLM/OpenAI moderation helpers
    └── _runner.py       # run_tools() convenience wrapper
```

Supporting directories:

- **`examples/`** — runnable examples covering LLMs, agents, resources, prompts, knowledge, and flows
- **`tests/`** — `tests/` (core), and a folder for each part: `agents/` (with `flows/`), `budget/`, `flow/`, `graph/`, `integration/`, `knowledge/`, `memory/`, `metering/`, `moderation/`, `nanope/`, `prompts/`, `resources/`, `toolkit/`
- **`research/`** — standalone Markdown reference guides (not part of the package)
- **`docs/`** — MkDocs site source

---

## 4. Capabilities Summary

| Area | Capability |
|------|------------|
| **Multi-provider** | One `LLM` class for Anthropic, OpenAI, xAI, Gemini, Meta. Model prefix auto-routes. |
| **Async-first** | `complete()` / `stream()` / `stream_events()` with `_sync()` wrappers. |
| **Streaming** | Text chunks (`stream`), typed events (`stream_events`), rich events with fallback. |
| **Structured output** | `OutputSchema` for constrained JSON, Pydantic model support. |
| **Multimodal** | `ImagePart`, `DocumentPart`, `CachePart` in message content. |
| **Extended thinking** | `ThinkingBlock` for reasoning traces. |
| **Tools** | `@tool` decorator + `ToolGroup` for schema and execution, with built-in utilities across multiple domains. |
| **Middleware** | `before`/`after` hooks on every LLM call. |
| **Retry** | `RetryConfig` with exponential backoff. |
| **Pricing** | Per-model pricing registry with cost tracking on `Response`. |
| **Model catalog** | Per-model limits, modalities, tools and reasoning through the adapter, each fact with its source and date. |
| **Batch** | `LLM.batch_submit()` / `batch_status()` / `batch_results()` plus `BatchRequest` / `BatchResult` types. |
| **Flows** | Composable Step orchestration — sequential, cyclic, DAG modes with Policy and Trace. |
| **Agent flows** | Built-in flow factories for ReAct-style loops, planners, tree search, and generate-review workflows — with per-phase LLM/tool/prompt overrides via `Agent`/`ReasoningSpec` and agent manifests. |
| **Graph** | `Graph` facade with `Node[T]`/`Edge`, algorithms (BFS, DFS, PageRank, etc.), persistence. |
| **Memory** | `GraphStore` with keyword/vector search, temporal/relational/property views, middleware. |
| **Resources** | TXT/Markdown/JSON/YAML/TOML loading, selection, serialization, provenance. |
| **Knowledge** | `KnowledgeRegistry` with category/tag filtering and Resource integration. |
| **Prompts** | Literal sections, typed templates, manifests, layouts, spans, fingerprints. |
| **Moderation** | `Moderator` protocol with `LLMModerator`, `OpenAIModerator`, and `ModerationMiddleware`. |
| **Server tools** | `code_execution()`, `web_search()`, `image_generation()` for provider-hosted capabilities. |
| **Metering & budgets** | LLM and tool calls inside a `MeterScope` are metered (a flow or agent run opens one, or joins the one around it); run-wide caps with `BudgetPolicy`; a `BudgetReport` on each run. |

---

## Quick Links

- [Getting Started](getting-started.md)
- [Flow Architecture](flow-architecture.md)
- [Agents and Capabilities](agents-and-capabilities.md)
- [Graph Layer](graph.md)
- [Examples](examples.md)
- [API Docs](api.md)
- [UV development guide](uv-guide.md)
