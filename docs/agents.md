# Agent & ReasoningSpec

`Agent` and `ReasoningSpec` are the high-level way to run an agent. A
`ReasoningSpec` *describes* how an agent reasons (a named strategy plus limits);
an `Agent` *binds* that spec to a runtime `LLM` and `ToolGroup` and runs it. The
spec is declarative and loads from config; the LLM and tools do not.

For the guided end-to-end path — code-first specs, per-phase configuration,
prompts, budgets, and manifests — start with
[Configuring Agents](configuring-agents.md); this page is the reference.

This is the recommended entry point. The underlying `*_flow()` factories
([Flow Architecture](flow-architecture.md)) remain available when you want to
build and wire a `Flow` by hand — `Agent` compiles every built-in strategy but
`completion` down to exactly one of them.

```
ReasoningSpec        →  build_flow()  →   Flow   →   Agent.run()  →  AgentResult
(strategy + limits)      (compile)        (run)
```

## Quick start

```python
from ai_arch_toolkit import LLM, ToolGroup
from ai_arch_toolkit.toolkit.agents import Agent, ReasoningSpec
from ai_arch_toolkit.toolkit.tools import datetime_now, wiki_search

llm = LLM("claude-sonnet-5")
tools = ToolGroup(wiki_search, datetime_now)

spec = ReasoningSpec(strategy="react", system="You are a concise research assistant.")
agent = Agent(spec, llm, tools)

result = agent.run_sync("Who wrote Dune, and what year was it published?")
print(result.text)
print(f"cost: ${result.cost:.4f}  tokens: {result.report.total_tokens}")
```

`Agent` compiles the `Flow` **once** in its constructor, so a single agent can be
run on many tasks without recompiling.

The agent holds its `ToolGroup` by reference, an empty one included: a group that
starts empty and is filled later (tools that arrive from an MCP server, say) is the
group the agent uses. A tool added to or removed from the group while the agent runs
(`group.add(...)`, `group.remove(name)`) is offered from the next ReAct turn on; the
`{tools}` catalog of a planner prompt and ReWOO's tool table are read when the agent
is built. An empty per-phase group (`deps={"executor_tools": ToolGroup()}`) gives
that phase no tools; it never falls back to the agent's.

## ReasoningSpec

A frozen, keyword-only dataclass. Every field has a default — `ReasoningSpec()`
is a valid ReAct spec. `knobs` and `llm_kwargs` are copied and frozen at construction
(read-only mappings): changing the dict you passed does not change the spec, and the spec's
own cannot be written to. The copy is shallow — a nested value is still yours. A spec can be
copied and pickled; to change one, build another with `dataclasses.replace(spec, ...)`.

| Field | Type | Default | Purpose |
|---|---|---|---|
| `strategy` | `str` | `"react"` | Which registered strategy to compile (see table below) |
| `system` | `str` | `""` | System prompt |
| `max_iterations` | `int` | `10` | Reasoning-loop cap (meaning is per-strategy) |
| `knobs` | `Mapping[str, Any]` | `{}` | Strategy-specific, **serializable** options |
| `policy` | `Policy \| None` | `None` | Default retry/timeout/confidence for each step of the compiled flow ([Flow Architecture](flow-architecture.md#policy-on-a-flow)) |
| `timeout` | `float \| None` | `None` | Wall-clock limit for the whole run, in seconds |
| `trace_capture` | `"keys" \| "full" \| "none"` | `"keys"` | What each step's trace records ([Flow Architecture](flow-architecture.md#what-a-trace-captures)) |
| `llm_kwargs` | `Mapping[str, Any]` | `{}` | Extra kwargs forwarded to the LLM (e.g. `temperature`); not `messages`, `system` or `tools`, which the strategy sends itself (a registered strategy too: it has the spec's `system` and the agent's tools) |
| `output_schema` | `OutputSchema \| type \| None` | `None` | Structured output; accepts a schema or supported model class (see table) |

`policy` applies to the steps of the strategy's own flow (listed per strategy in
[Flow Architecture](flow-architecture.md#agent-flows)). Strategies that run an inner
ReAct loop inside one step — `reflexion`, `plan_execute`, `llm_compiler`, `lats`,
`self_discovery`, and `generate_review` — do not pass it down, so a step
timeout there bounds that step's whole inner loop, and a retry there repeats it, with the
tools it had already called: in `llm_compiler` and in the planning step of `plan_execute` that is
the plan and all its steps. Bound individual model calls
with `LLM(timeout=..., retry=...)` and the whole run with `timeout`. When `timeout`
elapses, the step in flight is cancelled, nothing else starts, and the trace ends
with a `flow_timeout` step. Manifests set it with `strategy.timeout` or
`limits.timeout_seconds`.

`trace_capture` defaults to `"keys"`: each step's trace keeps the state keys it could read
and the artifact keys it returned, not their values (its result's own `value` and `error`
are kept). Use `"full"` to record deep copies of the values when debugging, or `"none"` for
metadata only. Strategies with an inner ReAct loop pass it to that loop. Manifests set it
with `strategy.trace_capture`.

`knobs` vs the dedicated fields: a field is dedicated when every strategy takes it
(`system`, `timeout`, `policy`, `trace_capture`; which phases get `system` varies
by strategy). Anything strategy-specific — `n_candidates` for `tot`, `threshold`
for `reflexion`, `max_cycles` for `generate_review` — lives in `knobs`, so a spec
stays a flat, config-friendly object.

> **Budgets are not on the spec.** A `ReasoningSpec` carries no `budget_policy`.
> Attach a run-level [budget](#budgets) at call time (`agent.run(task,
> budget_policy=…)`). Only a flow you build yourself — a `Flow` or a factory, run
> through [`Agent.from_flow`](#escape-hatch-agentfrom_flow) — carries one of its own.

## Strategies

`strategy` names a builder in the registry. Built-ins:

| `strategy` | Maps to | `output_schema`? | Key `knobs` |
|---|---|---|---|
| `react` *(default)* | `react_flow` | ✅ | `parallel_tool_calls`, `final_answer_hint`, `strip_tools_on_final`, `show_turn_counter` |
| `completion` | single LLM call (no tools loop) | ✅ | — |
| `plan_execute` | `plan_execute_flow` | — | `max_replans`, `max_iterations_per_step` |
| `rewoo` | `rewoo_flow` | — | — |
| `reflexion` | `reflexion_flow` | — | `threshold`, `max_retries` |
| `generate_review` | `generate_review_flow` | ✅ (generator only) | `max_cycles`, `max_review_iterations`, `reviewer_kwargs` |
| `self_discovery` | `self_discovery_flow` | — | `modules` |
| `llm_compiler` | `llm_compiler_flow` | — | `max_replans` |
| `tot` | `tot_flow` | — | `n_candidates`, `max_depth`, `search_strategy` |
| `lats` | `lats_flow` | — | `n_candidates`, `max_rollouts`, `exploration_weight` |

Multi-phase strategies additionally accept per-phase prompt knobs
(`planner_system`, `evaluator_system`, …) — see
[Per-phase configuration](#per-phase-configuration).

`completion` is the one strategy with no flow factory of its own — a plain
single-shot LLM call, handy as a baseline or for non-agentic steps in a larger
composition. `react`, `completion`, and `generate_review` support `output_schema`;
for `generate_review`, the schema is sent only to the generator, while the reviewer
keeps its plain-text `ACCEPT` / `RETRY` control protocol. Setting it on any other
strategy raises `ValueError` at `build_flow` time, not silently at runtime.

The registered names are discoverable at runtime:

```python
from ai_arch_toolkit.toolkit.agents import strategy_names
strategy_names()   # ('completion', 'generate_review', 'lats', 'llm_compiler', ...)
```

## Runtime dependencies: `deps`

Some strategies need a runtime object that **cannot** live in a config file — an
evaluator callable, a per-phase LLM or ToolGroup. These go in `deps`, separate
from the serializable `knobs`:

```python
spec = ReasoningSpec(strategy="reflexion", knobs={"threshold": 0.8})
agent = Agent(spec, llm, tools, deps={"evaluator": my_scorer})
```

Built-in strategies validate `deps` the same way they validate `knobs`: an
unknown key or a wrongly-typed value raises `ValueError` at build time, so a
typo like `evalutor` cannot be silently ignored. Custom strategies registered
without `allowed_deps` accept any dep name; their `dep_validators`, if any, still run.

Callable deps: `reflexion` → `evaluator`; `lats` → `evaluator_fn`. The
per-phase LLM/tool deps are listed in the next section.

## Per-phase configuration

Multi-phase strategies accept per-phase overrides through the two existing
buckets: **runtime objects** (`<phase>_llm`, `<phase>_tools`) go in `deps`, and
**prompts** (`<phase>_system`) go in `knobs`. Anything not overridden falls back
to the agent's default `llm`/`tools` and the strategy's built-in prompts.

```python
spec = ReasoningSpec(
    strategy="plan_execute",
    knobs={"planner_system": "Plan in at most three numbered steps."},
)
agent = Agent(
    spec, llm, tools,
    deps={"planner_llm": haiku, "executor_tools": narrow_tools},
)
```

| Strategy | Phase | `deps` keys | Prompt knob |
|---|---|---|---|
| `plan_execute` | planner | `planner_llm` | `planner_system` |
| | executor | `executor_llm`, `executor_tools` | — |
| | solver | `solver_llm` | `solver_system` |
| `rewoo` | planner | `planner_llm` | `planner_system` |
| | solver | `solver_llm` | `solver_system` |
| `reflexion` | executor | `executor_llm`, `executor_tools` | — |
| | reflector | `reflector_llm` | `reflector_system` |
| `generate_review` | generator | `generator_llm`, `generator_tools` | *(the spec's `system`/`llm_kwargs`)* |
| | reviewer | `reviewer_llm`, `reviewer_tools` | `reviewer_system`, `reviewer_kwargs` |
| `self_discovery` | reasoning | `reasoning_llm` | `select_system`, `adapt_system`, `plan_system` |
| | solver | `solver_llm`, `solver_tools` | `solver_system` |
| `llm_compiler` | planner | `planner_llm` | `planner_system` |
| | executor | `executor_llm`, `executor_tools` | — |
| | joiner | `joiner_llm` | `joiner_system` |
| `tot` | generator | `generator_llm` | — |
| | evaluator | `evaluator_llm` | `evaluator_system` |
| | solver | `solver_llm` | — |
| `lats` | rollout | `rollout_llm`, `rollout_tools` | — |
| | evaluator | `evaluator_llm` | `evaluator_system` |
| | solver | `solver_llm` | — |
| | reflector | `reflector_llm` | `reflector_system` |

Notes:

- Planner prompts may contain a literal `{tools}` token — the **only**
  substitution the framework performs. At build time it is replaced with the
  catalog of the tools that execute the plan (`executor_tools` when set, else
  the agent's tools), as `- name: description` lines, `(none)` when empty; a
  prompt without the token is never modified. The default planner
  prompts of `plan_execute`, `rewoo`, and `llm_compiler` carry the token, so
  tool awareness is visible in the declared text instead of appended silently.
  (`rewoo`'s planner needs the tool names to emit `#E1 = ToolName[arg]` steps —
  omit the token there only if your prompt manages tool naming itself.)
- `self_discovery`'s reasoning phase has no single system prompt — its three
  sub-prompts (`select_system`, `adapt_system`, `plan_system`) are plain knobs.
- `generate_review` still accepts the legacy `review_llm` / `review_tools` dep
  keys as aliases of `reviewer_llm` / `reviewer_tools`; passing a key together
  with its alias is an error.
- The spec-level `llm_kwargs` apply to **every** phase's LLM calls; a phase
  override changes who is called, not what is passed. `reviewer_kwargs` merges
  on top of the global `llm_kwargs`, winning per key. Neither may set `messages`,
  `system` or `tools` (`ValueError`): the tools come with the agent, and each
  strategy sends them only to the calls that run them.
- `react` and `completion` have no phases and reject any `deps`.

## AgentResult

`run`/`run_sync` return an `AgentResult` (frozen dataclass):

| Attribute | Type | Meaning |
|---|---|---|
| `text` | `str` | The final answer, extracted from the flow's state |
| `response` | `Response \| None` | The `Response` the answer came from (usage, citations, tool calls), if any |
| `flow_result` | `FlowResult` | The complete flow trace — step results, timing, metadata |
| `usage` | `Usage` | Cumulative token usage across the run |
| `cost` | `float` | Cumulative USD cost |
| `report` | `BudgetReport \| None` | The run's meter projection, set on every run — one without a budget is still measured ([Budgets](#budgets)) |
| `errors` | `tuple[str, ...]` | Error strings from the flow's failed steps ([When an inner loop fails](#when-an-inner-loop-fails)) |

### When an inner loop fails

Six strategies run a ReAct loop inside a step. When that loop ends in an error (the provider is
down, say), no answer is made of nothing:

| Strategy | What happens |
|---|---|
| `reflexion`, `self_discovery`, `generate_review` | The step fails with the loop's error, which is in `errors`; the spec's `policy` can retry it |
| `plan_execute` | The planner is asked again, with the plan and what each step gave. After the last plan, the solver reads `Error: …` in the place of the results that are missing; if every step failed, the run fails and nothing is solved |
| `llm_compiler` | The joiner reads `Error: …` in the place of the results that are missing. The planner is asked again only when every task failed or the joiner answers `REPLAN`; if every task of the last plan failed, the run fails and nothing is joined |
| `lats` | The rollout counts and adds nothing to the tree; if every rollout failed, the run fails |

An error the strategy worked around stays in the trace, among the step's `children`.

A model rarely writes a plan exactly as asked. The planners' `1.`, `1)`, `**1.**`, `Step 1:` and
indented lists are read alike, `$1. task` needs no `[deps: …]`, `#E1: tool[a[0]]` keeps its brackets,
and a plan with no list at all is run as one step. `rewoo` is the exception: without an `#E` line
no tool runs, and the solver answers with no evidence.

The strategies that read the task as text (all but `react` and `completion`) refuse one with an
image or a document (`ValueError`), before any call.

The meter is the single source of truth for spend — read totals off the result,
never by summing yourself. `result.cost` / `result.usage` are conveniences over
the same meter that populates `result.report`.

## Streaming

`Agent.iter(task)` yields the run's `FlowEvent`s as they happen and, once the loop
ends, exposes the same `AgentResult` that `run()` returns:

```python
async with agent.iter("Summarise the latest news on X.") as execution:
    async for event in execution:
        print(event.type, event.step_name)
print(execution.result.text)
```

Use `async with` (or `await execution.aclose()`) when you may stop early: a `break`
alone leaves the step in flight running while you still hold the execution.

From synchronous code, `Agent.iter_sync(task)` does the same on a background loop. A `break` stops
a run that nobody holds. A run that you hold goes on, up to 256 events ahead of you, and is billed:
`with` (or `execution.close()`) stops it:

```python
with agent.iter_sync("Summarise the latest news on X.") as execution:
    for event in execution:
        print(event.type, event.step_name)
if execution.result is not None:  # None when the loop stopped early
    print(execution.result.text)
```

In code that already runs an event loop (a notebook, an async app), use `iter()` and `run()`. A
`_sync` wrapper works there too, but it holds the loop until it ends, and `run_sync()` stops with
`TimeoutError` after 300 seconds (`AI_ARCH_SYNC_TIMEOUT` sets another limit).

Events come from the steps of the strategy's flow ([Flow Architecture](flow-architecture.md#streaming)).
An inner ReAct loop that runs inside one step reports through that step's
`step_start`/`step_end`, and each inner run appears in the trace among that step's
`children`, as a `react` entry holding its steps. The model's output streams: each LLM call a
step makes delivers its events as `llm_event`s (the inner ReAct loop's under the outer step), and
every `step_end` carries the step's trace entry, also for a step a timeout or a budget cut short
(see [Flow Architecture](flow-architecture.md#streaming)).

```python
async with agent.iter("Summarise the latest news on X.") as execution:
    async for event in execution:
        if event.type == "llm_event" and event.llm_event.kind == "text":
            print(event.llm_event.text, end="")
```

## Budgets

A run-level [`BudgetPolicy`](safety.md#cumulative-budgets) caps LLM calls, tool
calls, tokens, USD cost, and wall-time across the whole run — every step and every
nested sub-agent share one cumulative budget. Because the spec carries no budget,
you attach it at **call time** (it applies to any strategy):

```python
from ai_arch_toolkit import BudgetPolicy

spec = ReasoningSpec(strategy="plan_execute")
result = Agent(spec, llm, tools).run_sync(
    "Research X and summarise.",
    budget_policy=BudgetPolicy(max_llm_calls=10, max_cost=0.25),
)

if result.report and result.report.over_budget:
    print("caps reached:", result.report.breached)
```

`BudgetReport` exposes `llm_calls`, `tool_calls`, token tallies, `cost`,
`cost_uncertain` (a call couldn't be priced, so `cost` undercounts), `elapsed_s`,
`over_budget`, and `breached` (the caps reached, and the one that stopped the run). A run that ended
well with its last allowed call is `over_budget` too: `result.flow_result.denied_by` names the cap
that refused a call. It is `None` when none was refused, also when `max_wall_s` stopped the run
between two steps, and when the call refused was a batch, which has no cap to name. Enforcement happens **at the charge site**: a call
the meter denies never runs. Call caps are exact; token and cost caps are soft
under the default `reserve="none"` — a call admitted under the cap can overshoot
it — while `reserve="strict"` holds a worst-case estimate before each call. See
[Cumulative budgets in the safety guide](safety.md#cumulative-budgets) for
hard-vs-soft caps, `reserve` / `unpriced`, and the full model.

To attach usage sinks, a custom pricer, or retained meter events to one run, pass a
full `RunConfig` instead. It fully specifies the run's meter and takes precedence
over `budget_policy`, so put the controller in it to keep a budget:

```python
from ai_arch_toolkit import BudgetController, RunConfig

result = await agent.run(
    task,
    config=RunConfig(controller=BudgetController(policy), sinks=[my_sink]),
)
```

## From config: `ReasoningSpec.from_mapping`

Build a spec from a plain mapping (parsed JSON/YAML/dict) — handy for declarative
agent definitions:

```python
spec = ReasoningSpec.from_mapping({
    "strategy": "react",
    "system": "You are helpful.",
    "max_iterations": 6,
    "knobs": {"parallel_tool_calls": False},
})
```

`policy` accepts a `Policy` instance or a mapping of its fields
(`{"timeout": 30, "retry": {"max_retries": 2}}`). A `fallback` step has no mapping form,
so a policy that falls back is built as a `Policy` in code: the built-in strategies' steps
have no fallback of their own, so from a mapping `"on_timeout": "fallback"` finds nothing to
run and a timed-out step fails as with `"halt"`. `output_schema` accepts a
`{"name", "schema", "strict"}` mapping, an `OutputSchema`, or a supported model class such
as a Pydantic model. An unknown key, top-level or in `policy`, raises `ValueError` naming
it, as does a value in none of the accepted forms. A `None` (JSON's `null`) is a field that is
not set.

## File-backed agent manifests

Use `load_agent_manifest()` when configuration lives in versioned files. The
public loader supports `.agent.yaml`, `.agent.yml`, `.agent.json`, and
`.agent.toml`; YAML requires the `yaml` extra. It strictly rejects unknown
fields and resolves, in order, inherited parents, the child, an optional named
profile, and governed dotted-path overrides. Parsing is bounded, so an imported
manifest costs in proportion to its size: YAML aliases may expand only so far, no
file nests deeper than 100 levels, nor does an override with its dotted path, and a
parent that several manifests extend is read once (see
[Bounded parsing](resources.md#bounded-parsing)).

```yaml
version: 1
id: support.answer
extends: ../profiles/default.agent.yaml

strategy:
  name: react
  max_iterations: 6
  parallel_tool_calls: false

model: { provider: anthropic, model: claude-haiku-4-5, temperature: 0 }

prompts:
  system_manifest: ../prompts/support.prompt.yaml

limits:
  timeout_seconds: 30
  max_llm_calls: 6
  max_cost: 0.25
  reserve: strict

profiles:
  production:
    limits: { max_cost: 0.10 }

override_policy:
  allow: [model.model, model.temperature, limits.timeout_seconds]
  deny: [strategy, prompts, tools]
```

```python
from ai_arch_toolkit import LLM
from ai_arch_toolkit.toolkit.agents import Agent, load_agent_manifest

manifest = load_agent_manifest(
    "agents/support.agent.yaml",
    profile="production",
    overrides={"model.temperature": 0.2},
    allowed_roots=(project_config_root,),
)
spec = manifest.reasoning_spec(system=rendered_system, output_schema=Answer)
llm = LLM(**manifest.data["model"])  # the application builds the model
result = await Agent(spec, llm, tools).run(
    rendered_user,
    budget_policy=manifest.budget_policy(),
)
```

Relative prompt/tool-manifest paths are resolved against the file that declares
them, including paths inside embedded profiles, and cannot leave `allowed_roots`.
A relative path supplied by a runtime override resolves against the entry
manifest's directory. `manifest.fingerprint` is machine-path independent and
includes the selected profile, fully resolved configuration, and referenced
prompt/tool content; source and referenced fingerprints remain available
separately for provenance. With multiple allowed roots, source provenance keys
use `root[N]:relative/path` so equal relative paths cannot overwrite one another.

Manifest files and override values accept only canonical JSON-like data: null,
strings, booleans, integers, finite floats, arrays, and objects with string keys.
Executable or process-local objects are deliberately rejected; applications
resolve schema, prompt, tool, and adapter ids through their own allowlisted
registries. Secret-like fields are rejected in every source/profile before
selection and again after overrides. Override `deny` paths protect both their
ancestors and descendants, so replacing an allowed parent object cannot bypass a
denied child. No override is accepted when `override_policy.allow` is in none of the file, the files
it extends and the selected profile: list the paths that a program may change. A child inherits the
list of its parent, and `allow: []` in the child closes it. A path covers what is under it (`limits`
covers `limits.max_cost`).

A manifest's shape is declared once, and the loader checks every file against
it. A wrong type or an unknown field fails with its path
(`strategy.max_iterations must be a positive integer`, `unknown fields:
'stratgey' (did you mean 'strategy'?)`), and a `null` value means the field is
not set. `version`, `extends`, `profiles`, a profile, a phase, and the lists inside
`override_policy` and `request_variables` take no `null`: leave them out. A `null` knob under
`strategy.knobs` loads, but building the agent refuses it. The same declaration is
packaged as a JSON Schema, `ai_arch_toolkit/toolkit/agents/schemas/agent-manifest-v1.schema.json`,
for editors and other tools. JSON cannot tell `1` from `1.0`, so only the loader refuses an integer
written as `1.0`.

### What an agent file can hold

The toolkit uses some fields itself. The others are data: they are checked and kept in
`manifest.data`, and your application acts on them.

| Field | Used by |
|---|---|
| `version` | The loader: always `1`, and the only required field |
| `extends`, `profiles`, `override_policy` | The loader |
| `strategy`: `name`, `system`, `max_iterations`, `knobs`, `llm_kwargs`, `timeout`, `trace_capture`, and `react`'s own knobs | `reasoning_spec()` |
| `strategy.phases.<name>`: `system`, `system_file` | `reasoning_spec()`, as the phase's prompt knob |
| `strategy.phases.<name>.model` | `phase_models()`; `agent_from_manifest` gives each to your `llm_factory` |
| `limits.timeout_seconds` | `reasoning_spec()`; `strategy.timeout` wins when both are set |
| `limits`: `max_llm_calls`, `max_tool_calls`, `max_input_tokens`, `max_output_tokens`, `max_total_tokens`, `max_cost`, `max_wall_s`, `reserve`, `unpriced` | `budget_policy()`, which you pass to each run |
| `prompts.system_manifest`, `prompts.request_template`, `tools.manifest` | The local file they name must exist, and the fingerprint covers it; a value with `://` is kept unchecked. Your application loads both |
| `model`: `provider`, `model`, `profile`, `base_url`, `structured_output_mode`, `max_tokens`, `temperature` | Your application |
| `prompts`: `system`, `user`, `input_adapter`, `request_variables` | Your application: nothing here reaches the model by itself |
| `output.schema`, `tools.factory`, `result_adapter`, `id`, `description`, `phase`, `metadata` | Your application |

`prompts.system` is text for your application. The prompt that the agent sends is
`strategy.system`, or the `system=` you pass to `reasoning_spec()` or `agent_from_manifest()`.

A retry policy has no field, and `output.schema` is only a name for your application: pass `policy=`
and `output_schema=` to either of the two. What your program passes there replaces what the file says. `override_policy` governs
`overrides=` only, so a `system=` argument wins even when the file denies `strategy`.

### Per-phase prompts and models: `strategy.phases`

`strategy.phases` declares per-phase prompts and model choices declaratively —
the per-phase counterpart of the established top-level split, where
`strategy.system` flows into the spec and `model` is data the application
resolves:

```yaml
strategy:
  name: plan_execute
  phases:
    planner:
      system_file: ../prompts/planner.md      # or an inline `system:`
      model: { provider: anthropic, model: claude-haiku-4-5, temperature: 0 }
    solver:
      system: Solve tersely from the step results.
```

Prompts fold into the spec automatically: `manifest.reasoning_spec()` reads
`system` — or the content of `system_file`, at bridge time, re-verified against
the load-time hash so a file that changed since loading raises instead of
running unaudited content — into the canonical `<phase>_system` knobs.
`system_file` is **verbatim text**: no variables, no rendering (pointing it at
a `.prompt.*`/`.agent.*` manifest is rejected); to use the prompts system,
render in the application and declare the result. A declared planner prompt may
carry the `{tools}` token like the `planner_system` knob; the fingerprint pins the
declared form, and the token resolves against the runtime tools at build time.
Declaring both `strategy.phases.<name>.system` and
`strategy.knobs.<name>_system` is a load error: one declaration site per value.
A child that replaces its parent's `system_file` with an inline `system` sets `system_file: null`
too, since a phase takes one of them. TOML has no `null`: write that child in YAML or JSON.
`system_file` paths obey `allowed_roots` and join `referenced_fingerprints`, so
editing the prompt file changes the manifest fingerprint without touching the
YAML; dotted override governance covers `strategy.phases.*` like any other
subtree, and secret scanning walks phase model configs.

Phase `model` configs carry the same contract as the top-level `model` section:
validated data, never constructed by the loader. Read them with
`manifest.phase_models()` and resolve them yourself, or let
`agent_from_manifest` do the wiring:

```python
from ai_arch_toolkit.toolkit.agents import agent_from_manifest

agent = agent_from_manifest(
    manifest, llm, tools,
    llm_factory=lambda phase, cfg: LLM(**cfg),   # app-owned resolution
)
```

`LLM(**cfg)` keeps the provider, address, temperature and `max_tokens` of the file. When a file
uses them, leave out `profile`, a name for the application's own use that an `LLM` ignores
with a warning, and a `max_tokens` or `temperature` that is `null`, which an `LLM` refuses.

`llm_factory(phase, model_config)` runs once per declared phase model and binds
the result as the canonical `<phase>_llm` dep. An explicit `deps` entry for a
phase wins over the factory; a declared phase model with neither is an error.
The top-level `model` stays the application's: `agent_from_manifest` does not
apply it. Read `manifest.data["model"]` and build the default `LLM` from it.

Validate manifests statically in CI — registry-aware checks (strategy name,
phase names, knob names and values) on top of the loader's shape checks:

```bash
ai-arch agent validate agents/support.agent.yaml --allowed-root .
ai-arch agent inspect agents/support.agent.yaml --allowed-root .
```

`--allowed-root` (repeatable) mirrors the loader's `allowed_roots` — without it
only the manifest's own directory may be referenced, so layouts that keep
profiles or prompt files in sibling directories need it. `inspect` prints the
resolved config and fingerprint. `--import MODULE` (repeatable) imports a module
first, found from the current directory too: the one that registers your own
strategies. It runs that module's code, so name only one you trust.

`validate` runs the loader with all its checks, then checks one resolved config —
the base one, or the one `--profile NAME` selects, so run it for the base and for
each profile — against the strategy registry of the `ai-arch` process: the
strategy name, the declared phases, a phase `model` only where the strategy takes
that `<phase>_llm`, and knob names and values, phase prompts included. That registry
holds the built-in strategies and those that the modules named with `--import`
register; any other name fails with `unknown strategy`. `agent_from_manifest`
runs the knob checks too, and the dep checks, when it builds the agent. `validate` does not check
what the application resolves at run time — model ids and providers, tools, output schemas,
`llm_kwargs`, deps — and only fingerprints the files under `prompts` and `tools.manifest`
(`ai-arch prompt validate` checks a prompt manifest); it takes no overrides.

## Escape hatch: `Agent.from_flow`

When you have built a `Flow` by hand (any composition of `Step`s) and want the
same `run`/`iter`/`AgentResult` surface, wrap it directly — no `ReasoningSpec`
needed:

```python
agent = Agent.from_flow(my_flow, init_state=lambda task: {"messages": [user(task)]})
```

`init_state` builds the per-task operational state: a callable mapping the task
to a dict, a fixed dict (task ignored), or `None` for the default
`{"messages": [user(task)]}`.

The run's answer (`AgentResult.text`) is the text the flow leaves under `"answer"`,
and `AgentResult.response` the `Response` it leaves under `"response"`. A flow that
leaves no `"answer"` answers with its last step's value, the way a nested flow's
value is its last step's: the text of a `Response` (which is then also
`AgentResult.response`), an empty string for `None`, or `str()` of anything else.

## Composition: `Agent.as_step`

`agent.as_step()` returns the agent as a `Step`, so an agent can become one node
inside a larger `Flow` — multi-agent pipelines without leaving the Flow model:

```python
pipeline = Flow(
    researcher.as_step(name="research"),
    writer.as_step(name="write", task=lambda snap: f"Write an article from: {snap['answer']}"),
    name="article",
)
state = State(operational={"task": "Why are there two tides a day?"})
await pipeline.run(state)
print(state["answer"])  # the writer's
```

- **Its task** is the outer state's `"task"`, or the last user message of its `"messages"`. A
  strategy that reads a conversation (`react`, `completion`) takes `"messages"` whole when there
  is one, and asks the `"task"` at its end unless the conversation is already waiting for it.
  `task=` builds it from the state instead: above, the writer works from the researcher's
  answer; without it, both would answer the same question.
- **Each run starts afresh**, from the agent's own initial state, so two agents, or one agent in a
  loop, never read each other's progress. The agent sees the outer state's `current`, `persistent`
  and `world` layers, and none of its other working keys.
- **It leaves its answer and nothing else**: the text under `"answer"`, also the step's value, and
  the `Response` behind it under `"response"`. Of two agents in one parallel wave, the state keeps
  the answer of the one declared last; read each from `result.results["research"].value`.
  A run that fails leaves the answer before it: in a flow that goes on (`on_exhausted="continue"`),
  look at `result.results["research"].error` before trusting `"answer"`.
- **`name=`** names the step. Two agents of one strategy need one each: the default is the
  strategy's name, and a flow refuses two steps with the same one.

`agent.flow` is the compiled `Flow` itself. Nested as it is, it works on the outer state directly
(see [Flow as Step](flow-architecture.md#composition-flow-as-step)).

## Custom strategies

A strategy is a named recipe implementing the `StrategyBuilder` protocol
(`build(ctx) -> Flow`, `init_state(task) -> dict`, `supports_output_schema`).
The simplest path is `FlowStrategy`, which adapts a flow factory plus an
initial-state function; register it under a stable name:

```python
from ai_arch_toolkit.toolkit.agents import (
    BuildContext, FlowStrategy, register_strategy,
)

def build_my_flow(ctx: BuildContext):
    s = ctx.spec
    return my_flow(ctx.llm, ctx.tools, system=s.system, depth=s.knobs.get("depth", 2))

register_strategy("my_strategy", FlowStrategy(build_my_flow, my_initial_state))

# Now usable by name:
agent = Agent(ReasoningSpec(strategy="my_strategy", knobs={"depth": 3}), llm, tools)
```

Like the built-ins, a strategy's flow should leave its answer under `"answer"`
and the `Response` it came from under `"response"`, also when it runs out of
turns (see [`Agent.from_flow`](#escape-hatch-agentfrom_flow) for a flow that doesn't).

`BuildContext` carries `spec`, `llm`, `tools`, and `deps` — read serializable
config from `spec`/`spec.knobs` and runtime objects from `deps`. `FlowStrategy`
also accepts `allowed_knobs`/`knob_validators` and, symmetrically,
`phases`/`allowed_deps`/`dep_validators`; leave `allowed_deps` as `None` to accept
any dep name (`dep_validators` still run), or declare a set so typos fail at build
time like the built-ins.

## Lower-level functions

`Agent` is a thin facade over three functions, exposed for when you want the
pieces:

- `build_flow(spec, llm, tools, *, deps=None) -> Flow` — compile a spec to a
  task-independent `Flow`.
- `initial_state(spec, task) -> dict` — build the per-task operational state for
  the spec's strategy.
- `extract_text(state, flow_result) -> str` — the answer of a finished run: the
  flow's `"answer"`, or its last step's value when it left none.
