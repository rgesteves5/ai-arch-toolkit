# Pricing & Cost Tracking

A response's cost is estimated from a built-in pricing registry — so you can track and cap spend without wiring up your own price table. This page covers the prices; for seeing and capping what runs spend, start at [Cost Control & Budgets](cost-control.md).

## Automatic cost estimation

```python
response = await llm.complete("Hello")
print(f"${response.cost:.6f}")  # e.g. $0.000342
```

Costs come from a bundled pricing registry (`_default_pricing.toml`) covering the supported models,
and some models reached through an OpenAI-compatible `base_url`: DeepSeek (`deepseek-flash`,
`deepseek-v4-pro`, at the peak-hour price), Mistral (`mistral-small-2603`, `codestral-2508`) and
Poolside's `poolside/laguna-s-2.1` on OpenRouter.
When the provider reports the call's cost itself (xAI does), `response.cost` is that amount. It is
`None` when the model has no price, or when the provider reported no usage (an
OpenAI-compatible server that sends no usage chunk, an Images API answer with `usage: null`, a
Gemini answer whose `usage_metadata` sets no counter): an unknown cost is never zero. Under a meter
such a reply is bounded at its worst case and counted in `unmeasured_delivery_count`
([Cost Control & Budgets](cost-control.md)). A model billed per image reports its usage by the
images it drew, with or without tokens.

`response.cost` never follows the prices of a run (`RunConfig(pricer=...)`): inside such a run, read
the cost from the meter. For a call with a hosted web search or code execution, `response.cost` is
the price of the tokens alone. The meter counts the whole call as an unknown cost
(`cost_uncertain`) and adds nothing to `report.cost`.

Image models are priced too. Their image tokens take `image_input` and `image_output` (USD per
1M, with `batch_image_input` and `batch_image_output`; left out, a batch image rate falls back to
the image rate, and an image rate to the text rate), and a model billed per image takes `per_image`
(and `batch_per_image`), in USD per image. The batch rates apply only when `batch_input` is set too,
and 0 will do:

```python
pricing.register("my-image-model", ModelPricing(input=5.0, image_output=30.0))
pricing.register("my-flat-image-model", ModelPricing(per_image=0.02))
```

An OpenAI turn that drew with the hosted `image_generation()` tool costs the turn plus the image
at its image model's rates ([Image Generation](images.md)).

## Pricing registry

```python
from ai_arch_toolkit import pricing

# Check if a model has pricing
pricing.has("claude-sonnet-5")  # True

# Get pricing details
p = pricing.get("claude-sonnet-5")
p.input   # USD per 1M input tokens
p.output  # USD per 1M output tokens

# Estimate cost (None means the model has no registered pricing)
cost = pricing.estimate_cost(
    "claude-sonnet-5",
    input_tokens=1000,
    output_tokens=500,
)

# Register custom pricing through the public API
from ai_arch_toolkit import ModelPricing
pricing.register("my-model", ModelPricing(input=1.0, output=3.0))

# A family of local models, priced at zero explicitly
pricing.register("llama3", ModelPricing(), match="prefix")

# List all priced models
pricing.list_models()
```

The registry knows rates only. A model's limits, modalities, tools and reasoning, each with its
source, are the [Model Catalog](model-catalog.md)'s (`model_catalog`): a separate registry,
which never matches a family prefix, so a price for `llama3` by prefix has no catalog entry.

### Promotional prices

A price can say the last day it applies and the price from the day after. The registry reads the
price of the day (UTC) at every lookup, so the meter switches on its own when a promotion ends
(D50):

```python
from datetime import date

pricing.register(
    "my-model",
    ModelPricing(input=1.0, output=2.0, until=date(2026, 12, 31), then=ModelPricing(input=2.0, output=4.0)),
)
price = pricing.get("my-model", on=date(2026, 12, 31))  # that day's price; today's without on=
price.until, price.then                                  # its last day, and the price after it
pricing.get("my-model", on=date(2027, 1, 1)).input       # 2.0
```

In a TOML file, `until` is a date and the next price is a `then` table:

```toml
["my-model"]
input = 1.0
output = 2.0
until = 2026-12-31

["my-model".then]
input = 2.0
output = 4.0
```

### Paid tools

A tool that calls a paid API is priced in the same table, under `[tools]`, by the tool's name,
per unit its service bills: a request for Brave Search, a credit for Tavily (D56). Under a strict
budget or a shared `max_cost`, the meter holds one unit before the call, and refuses a call that
does not fit. With any budget, or with none, it charges the units
the service billed when the call ends. A request the service refused (no key, a 401, a 429, a
network error) costs nothing. A tool that bills nothing is free without an entry, or takes what a
custom pricer gives it. A tool that bills under a name with no entry has an unknown cost. A tool stopped by its time limit is charged what was billed until then; a second request
still under way is not in the report.

```python
from ai_arch_toolkit.core import ToolPricing, pricing

pricing.get_tool("brave_search")                         # ToolPricing(per_unit=0.005)
pricing.register_tool("brave_search", ToolPricing(per_unit=0.003))   # your plan's price
pricing.list_tools()                                     # ["brave_search", "tavily_search"]
```

```toml
[tools.my_search]
per_unit = 0.01
until = 2026-12-31           # optional, as for a model

[tools.my_search.then]
per_unit = 0.02
```

A tool of your own bills through the toolkit's HTTP door: declare its API with
`Api(..., billed_as="my_search")` (and `bill_units=` to read the units its answer reports), and
each request the service accepts is charged at the `[tools.my_search]` price.

### How a model id finds its price

A model id is priced by its own entry, or as a dated snapshot of an entry:
`claude-haiku-4-5-20251001`, `gpt-4o-2024-08-06`, `grok-4-0709`, and `-latest` ids take the price of
the id they snapshot, unless they have an entry of their own (as `gpt-4o-2024-05-13` had). A variant
never inherits the entry its name starts with: `o3-pro`, `gpt-4o-audio-preview`, and
`gemini-2.5-flash-image` have no price from `o3`, `gpt-4o`, or `gemini-2.5-flash`.
`register()` is exact by default and also covers the model's dated snapshots;
`match="prefix"` prices every id that starts with the given one, for a family of local models, and
an id's own entry always wins over a prefix. A TOML file loaded with `pricing.load(path)` takes the
same options per entry: `aliases = [...]` for other ids billed at the entry's rates, and
`match = "prefix"`. A key that is neither these nor a rate is refused (`ValueError`), and nothing of
that file is loaded: a misspelt `output` would price every answer at zero.

`ModelPricing` also supports cache, batch, long-context, and fast-mode rates. Mode-specific
cache and long-context fields (`batch_cache_*`, `batch_long_context_*`, `fast_cache_*`, and
`fast_long_context_*`) allow these tariffs to combine correctly; omitted fields fall back to
the selected mode's base rates, then standard rates. Fast-mode rates are for
`pricing.estimate_cost(..., is_fast=True)`: no adapter asks for a fast mode, so no call is priced
at them. Tokens written to or read from a cache with no rate of its own are billed as plain input.
What Anthropic reports as written for an hour (`Usage.cache_write_1h_tokens`, part of
`cache_write_tokens`) costs twice the input. The prompt measured against
`long_context_threshold` is the input with its cache writes and reads. By default a prompt pays
the long-context rates only over the threshold, as Claude Haiku 5.5 does (a prompt over 100,000
tokens pays five times every rate, batch included; 100,000 itself pays the standard ones);
`long_context_inclusive=True` selects the premium tier at the threshold itself, as required by
xAI.

## Unpriced models under a meter

A metered call must be priceable before it is sent. Inside a `MeterScope` (every `Flow` and
`Agent` run opens one, with or without a budget), a call to a model the scope's pricer cannot price
raises `UnpricedModelError` before anything is sent. It is a `RequestError`, so it is neither
retried nor passed to a fallback, and its message names the `pricing.register(...)` call that fixes
it. A local model registers an explicit zero:

```python
pricing.register("llama3.2", ModelPricing())
```

Without a scope nothing is checked: the call runs and `Response.cost` is `None`. Server tools
(priced per use) are the other unknown cost; `BudgetPolicy(unpriced=...)` governs them.

## Cost tracking across flows

Every `Flow`/`Agent` run opens a meter (measure-only unless you attach a budget). The meter is the **single source of truth** for what the run consumed — read it off the result rather than summing anything yourself:

```python
result = await flow.run(state)

report = result.meter                # BudgetReport (None only if unmetered)
print(f"Total cost: ${result.total_cost:.4f}")        # == report.cost
print(f"{report.llm_calls} LLM calls, {report.total_tokens} tokens")
if report.cost_uncertain:            # some call couldn't be priced -> cost is a lower bound
    print(f"Cost bound: {report.cost_at_most!r}")  # None if any cost is unbounded

# Per step: what the meter measured in the step's own span (None for a skipped step)
for st in result.trace.steps:
    if st.metered is not None:
        print(f"  {st.name}: {st.duration:.1f}s, ${st.metered.cost.to_float():.4f}")
```

`Agent` results expose the same via `agent_result.report` / `.cost` / `.usage`.

`report.cost` is known spend. `report.cost_at_most` adds the retained bounds of indeterminate failed
attempts, and of replies delivered without their usage; it is `None` if any cost is unbounded.
`report.unmeasured_delivery_count` counts those replies: they were delivered, but their cost was
not measured, so a bill made from the meter raises an alarm on them (D67). `report.cost_uncertain` is true for either kind of
uncertainty. Retries and fallback calls each consume a call count. An unbilled 429 contributes zero
cost; a failed response, transport timeout or abandoned stream can consume a bounded allowance
without becoming reported spend. A failed response that reports its usage (Meta's
`response.failed`) is settled at that usage's price instead. Each adapter's `delivery` follows its
provider's documented billing ([LLM Facade → Provider errors](llm.md#provider-errors)).

Bounded uncertainty enters `max_cost` and per-step cost checks. `unpriced="fail_closed"` applies
only to unknowns with no bound. Every failure that may have been billed gets a bound, with or
without a budget: a strict budget's own worst-case hold, or else the worst case of the request's
facts at the run's prices (D49). Only what has no price or no limit stays unbounded: a provider-hosted
tool, a pricer that fails, or a call sent with no output token limit.
Strict reservations also cover tools priced by a custom `Pricer`. Use
`budget_scope(policy, pricer=...)` to wire the same pricer into reservation and settlement.

## Run-wide budgets

To **cap** a flow's spend (and calls, tokens, and wall-time) rather than just measure it, attach a `BudgetPolicy`:

```python
from ai_arch_toolkit import Flow, BudgetPolicy

flow = Flow(*steps, budget_policy=BudgetPolicy(max_cost=0.50, max_llm_calls=20))
```

See [Cost Control & Budgets](cost-control.md) for what each cap guarantees and the recipes, and [Tool Governance & Safety → Cumulative budgets](safety.md#cumulative-budgets) for the full budget model and enforcement behavior, and [A budget several runs share](safety.md#a-budget-several-runs-share) for one ceiling that runs in parallel spend from.

---

See also: [LLM Facade](llm.md) · [Middleware](middleware.md) for a cost-guard middleware pattern.
