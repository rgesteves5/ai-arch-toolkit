# Model Compatibility

This page lists the 47 model IDs tracked by the live probe inventory
(`scripts/model_probe_models.toml`), what framework features were verified against them, and
which of them read images, by their providers' pages.

For each model's limits, modalities, tools and reasoning in code, with a source and a date per
fact, use the [Model Catalog](model-catalog.md) (`model_catalog`). This page records the live
runs that check them.

The baseline below comes from the manual live probe runner:

```bash
set -a; source .env; set +a
uv run python scripts/probe_models.py --suite full --timeout-seconds 120 --max-retries 1
```

Latest recorded full run, over the 28 models the inventory held then:

- Date: 2026-04-28
- Models: 28
- Probe scenarios: 147
- Passed: 144
- Failed: 3
- Report artifact: `scripts/output/model-probes/20260428T015941Z.md`

Latest full OpenAI run, over the 13 OpenAI models of the inventory then, after OpenAI's own host
moved to the Responses API:

- Date: 2026-10-02
- Models: 13
- Probe scenarios: 77
- Passed: 77
- Failed: 0
- Report artifact: `scripts/output/model-probes/20261002T041947Z.md`

Latest runs, one per model, after the provider SDKs and the model tables were updated:

- Date: 2026-12-22
- Passed every scenario, `vision` included (7 of 7 each): `gpt-6.3-astra`, `gpt-6.2-astra`,
  `gpt-6.2-sol`, `gpt-6.1-terra`, `gemini-helium`, `gemini-3.5-flash-lite`,
  `gemini-3.1-flash-lite`, `gemini-2.5-flash-lite`, `muse-wonder-1.0`, `muse-ember-1.0` and
  `muse-ember-1.1`
- In part: `gemini-4-hydrogen` (5 of 7, then the free tier's quota ran out) and
  `gemini-3.6-flash` (plain, structured and JSON mode; the others met a 503 or were not reached)
- No result: `gemini-3.8-flash` (503, then the quota), `gemini-4-neon` and `gemini-4-carbon`
  (paid projects only), and every Anthropic and xAI model (both accounts are out of credit). So
  `claude-opus-5-6`, `claude-sonnet-5-6`, `claude-fable-5-2`, `claude-opus-5-5`,
  `claude-sonnet-5-5`, `claude-haiku-5-5` and `grok-4.7` have never run live.

`muse-spark-1.3` (2026-09-13), `gpt-6-sol`, `gpt-6-luna` (2026-09-25), `gpt-6-astra` and
`gpt-6.1-sol` (2026-10-02) passed runs of their own.

Generated probe artifacts are local diagnostic files and are ignored by git.

The tables record each model's latest live run. The text above each table gives the adapter's
current rules, which follow each provider's documentation per model (OpenAI's efforts were also
measured live): an option a model does not take raises `RequestError` before anything is sent, or
is dropped. A `thinking_budget` is dropped with a warning on a model that takes none, `logprobs`
without one on Claude, Gemini and Grok, and others where the text says so. A name that the adapter does not know is left out with a
warning. A model that it does not know gets the rules of the provider's current generation; on
OpenAI it gets looser ones (the row "A model not listed").
`tests/integration/test_provider_hardening_live.py` holds the cheap owner-run checks of those
rules (`pytest -m live_api -k <provider>`).

## Status Legend

| Status | Meaning |
|---|---|
| Pass | Live probe passed through the framework. |
| Fail | Live probe reached the provider but the behavior did not satisfy the scenario. |
| Unsupported | Provider rejected the model or capability for the current API path. |
| Not probed | The scenario is not enabled for that model in the inventory. |
| Auto | The model/provider reasons automatically; no explicit framework thinking knob is sent. |

## Probe Scenarios

| Scenario | What It Verifies |
|---|---|
| Plain | `LLM.complete()` returns the requested text. |
| Tools | Client-side tool call round trip through `ToolGroup` and `run_tools()`. |
| Structured | `OutputSchema` native structured output produces `response.parsed`. |
| JSON mode | `json_mode=True` returns parseable JSON text. |
| Stream | `LLM.stream()` yields chunks and final response text. |
| Thinking | `thinking=True` is accepted and returns a coherent final response. Thinking blocks are observational unless a model config requires them. |
| Vision | A small image in a user message is read: the colour of a red square. Passed on eleven models on 2026-12-22 (above); see [Image input](#image-input). |

## OpenAI

The host decides the API. OpenAI's own host (no `base_url`, or a `base_url` on `api.openai.com`)
is driven through the Responses API, the only OpenAI API that takes tool calls while GPT-5.4 and
later models reason
([migration guide](https://developers.openai.com/api/docs/guides/migrate-to-responses)). Any
other `base_url` is an OpenAI-compatible server: it gets Chat Completions, with `max_tokens` and
none of the rules below.

On OpenAI's host:

- Requests are stateless (`store: false`). Each response carries its reasoning encrypted, and
  appending `response.to_message()` to the conversation replays it on the next call, to the same
  model family only ("Persisted reasoning can be reused only within the same model family",
  [reasoning guide](https://developers.openai.com/api/docs/guides/reasoning)). The adapter takes
  a generation as a family: `gpt-6` (Astra, Sol, Luna), `gpt-6.1`, `gpt-5.6`, and so on.
- `max_tokens` is sent as `max_output_tokens`. `thinking=True` sends `reasoning.effort`
  (`thinking_effort`, else `"high"`), checked against the model's efforts (below), with
  `summary: "auto"`: the summaries become `Response.thinking` (there is none at `"none"`).
  `thinking_effort` applies alone too; with neither, no effort is sent and the model runs at its
  default effort.
- Tool calls work at any effort. Function tools are sent with `strict: false`: left out, OpenAI
  rewrites the schema into strict mode and makes its optional parameters required (live,
  2026-10-02). `web_search()` without config runs as the hosted `web_search` tool (billed per
  call, so metering treats its cost as unknown); `code_execution()`, or `web_search()` with a
  config, raises `RequestError`. `image_generation()` takes its options
  ([Image Generation](images.md)).
- From GPT-6.2 on, and for a model not listed, the system prompt goes as a `developer` message
  that opens `input`, instead of in `instructions`: these models append `instructions` after
  `input`, which leaves the system prompt out of the prompt cache
  ([GPT-6.2 guide](https://developers.openai.com/api/docs/guides/latest-model)). Live on
  2026-12-22, a second call with the same 4,400-token system prompt read it from the cache
  ($0.0005 instead of $0.0111).
- The tokens OpenAI writes to its cache (GPT-5.6 and later, 1.25x the input rate) are counted
  apart, in `Usage.cache_write_tokens`, and priced at that rate.
- Structured output goes in `text.format`: `output_schema` (a strict schema is normalized to
  OpenAI's strict subset) or `json_mode`. `stop`, `seed`, `frequency_penalty`,
  `presence_penalty`, and a raw `response_format` raise `RequestError` before sending, since the
  Responses API has no place for them (live, `stop` and `seed` got a 400 and the two penalties a
  500 after about 90 seconds).
- `logprobs=True` asks for the output text's token logprobs, which `Response.logprobs` holds (a
  tuple of the SDK's `Logprob`).
- `count_tokens` uses `POST /v1/responses/input_tokens`. Batches are submitted to
  `/v1/responses` ([batch guide](https://developers.openai.com/api/docs/guides/batch)); a batch
  submitted to Chat Completions before still reads.
- A failure reported inside a response or a stream gets status 429 for `rate_limit_exceeded` and
  500 for `server_error` ([error codes](https://developers.openai.com/api/docs/guides/error-codes));
  any other code raises `ResponseError`.
- The models OpenAI has shut down have no price or rules of their own here: by 2026-10-23
  `gpt-3.5-turbo`, `gpt-4`, `gpt-4-turbo`, `gpt-4.1-nano`, `o1`, `o1-pro`, `o3-mini` and
  `o4-mini`; on 2026-12-01 `gpt-image-1.5`, `chatgpt-image-latest` and `gpt-image-1-mini`; on
  2026-12-11 `gpt-5`, `gpt-5-mini`, `gpt-5-nano`, `gpt-5-pro` and `o3`. Next are `gpt-4o`,
  `gpt-4o-mini`, `gpt-4.1` and `gpt-4.1-mini` (2027-01-14), `gpt-image-2` (2027-02-10), and
  `gpt-5.3-codex`, `gpt-5.4-nano` and `gpt-5.1` (2027-04-01)
  ([deprecations](https://developers.openai.com/api/docs/deprecations)).

### Efforts per model

Each reasoning model's efforts, and the effort a request without one runs at, were measured live
on 2026-10-02: one request per effort and model, reading back the effort the response reports.
Those of GPT-6.3 Astra, GPT-6.2 Astra and Sol and GPT-6.1 Terra come from their model pages.
Some models take less than their pages list (GPT-5.5 refuses `max`). A model that reasons, at the
effort sent or by default, takes no `temperature` other than 1, so the adapter drops it (the `LLM`
always sends one); a GPT-6 model that reasons takes no sampling parameter or logprobs at all
("When reasoning effort is not `none`, remove `temperature`, `top_p`, and `top_logprobs`",
[latest-model guide](https://developers.openai.com/api/docs/guides/latest-model)).

| Models | Efforts | With no effort sent | Sampling while it reasons |
|---|---|---|---|
| `gpt-6.3-astra`, `gpt-6.2-astra`, `gpt-6.2-sol`, `gpt-6-astra`, `gpt-6.1-sol` | `low`, `medium`, `high`, `xhigh`, `max` | `medium` (always reasons) | dropped, logprobs too |
| `gpt-6.1-terra`, `gpt-6-sol`, `gpt-6-luna` | `none`, `low`, `medium`, `high`, `xhigh`, `max` | `medium` | dropped, logprobs too |
| `gpt-5.6`, `gpt-5.6-sol`, `gpt-5.6-terra`, `gpt-5.6-luna` | `none`, `low`, `medium`, `high`, `xhigh`, `max` | `medium` | `temperature` only at 1 |
| `gpt-5.5` | `none`, `low`, `medium`, `high`, `xhigh` | `medium` | `temperature` only at 1 |
| `gpt-5.4`, `gpt-5.4-mini`, `gpt-5.4-nano`, `gpt-5.3-codex`, `gpt-5.2` | `none`, `low`, `medium`, `high`, `xhigh` | `none` | `temperature` only at 1 |
| `gpt-5.4-pro`, `gpt-5.2-pro` | `medium`, `high`, `xhigh` | `medium` (always reasons) | `temperature` only at 1 |
| `gpt-5.5-pro` | `medium`, `high`, `xhigh` | `high` (always reasons) | `temperature` only at 1 |
| `gpt-5.1` | `none`, `low`, `medium`, `high` | `none` | `temperature` only at 1 |
| `gpt-4o`, `gpt-4o-mini`, `gpt-4.1`, `gpt-4.1-mini` | none (`thinking` or an effort raises `RequestError`) | does not reason | — |
| A model not listed | every effort the SDK names | `medium` | `temperature` only at 1 |

`thinking_effort` applies on its own: to keep a model that reasons by default from reasoning,
pass `thinking_effort="none"` where it takes `"none"`.

### GPT-6.3 Astra, GPT-6.2 Astra and GPT-6.2 Sol (added 2026-12-22)

`gpt-6.3-astra` and `gpt-6.2-astra` cost $8 input and $40 output per million tokens, and
`gpt-6.2-sol` $2 and $10: cached input at 5% of input, cache writes at 1.25x, batch at half, fast
at double, and a request over 272K input tokens priced wholly at the long-context rates. All three
have a 1,050,000-token context window (922,000 in, 128,000 out) and read text and images. They
follow Astra's rules: they always reason (`low` to `max`, `medium` when none is sent), take no
sampling or logprob parameters, and call tools at any effort. All three passed every probe live
on 2026-12-22. OpenAI drops the replayed reasoning when an earlier message was edited, and the
answer goes on without it
([guide](https://developers.openai.com/api/docs/guides/latest-model),
[pricing](https://developers.openai.com/api/docs/pricing)).

`gpt-6.2-cyber` ($40 and $200, Daybreak access, no batch) and `gpt-rosalind-research` ($5 and
$25, approved organizations) are priced only. `gpt-6-rosalind` costs $10 and $50 through
2026-12-31, then $15 and $75.

### GPT-6.1 Terra, GPT-6 Cyber and GPT-6 Rosalind (added 2026-11-17)

`gpt-6.1-terra` (released 2026-10-26) costs $1 input and $5 output per million tokens, cached
input $0.05, with batch, long-context (a request over 272K input tokens, priced wholly at $2 and
$7.50), and fast pricing. It follows Sol and Luna's rules: efforts `none` to `max` (no
`minimal`), `medium` when none is sent, sampling parameters only at `none`. Its context window is
1,050,000 tokens (922,000 in, 128,000 out), text and images in. Every probe passed live on
2026-12-22; OpenAI's guide says its tool calls need the Responses API, which is the one the
adapter uses. See the [model page](https://developers.openai.com/api/docs/models/gpt-6.1-terra).

`gpt-6-cyber` (Daybreak Red access, no batch) and `gpt-6-rosalind` (approved life-sciences
organizations, no model page) are priced only, at $20 and $100, and $15 and $75, per million
tokens, with long-context rates over 272K (Rosalind at a promotional price through 2026-12-31,
above); their efforts are not published, so they get the rules of a model not listed (above).

### GPT-6 Astra (added 2026-09-04)

`gpt-6-astra` is registered with standard, cached, batch, long-context, and fast pricing. It
takes no `none` (nor `minimal`) effort, so it always reasons, at `medium` unless sent another
effort, and takes no sampling or logprob parameters. It calls tools at any effort; every probe
passed live on 2026-10-02.
See the [official Astra guide](https://developers.openai.com/api/docs/guides/latest-model)
and [model pricing](https://developers.openai.com/api/docs/models/gpt-6-astra).

### GPT-6.1 Sol (added 2026-10-01)

`gpt-6.1-sol` is registered with standard, cached, batch, long-context (above 272K input
tokens), and fast pricing: GPT-6 Sol's rates, with cached input at 5% of input instead of 10%.
Unlike `gpt-6-sol`, it takes no `none` (nor `minimal`) effort, so it follows Astra's rules: it
always reasons, at `medium` unless sent another effort, takes no sampling or logprob parameters,
and calls tools at any effort. Every probe passed live on 2026-10-02. See the
[model page](https://developers.openai.com/api/docs/models/gpt-6.1-sol).

### GPT-6 Sol and Luna (added 2026-09-25)

The GPT-6 family is Astra, Sol, and Luna, with GPT-6.1 Sol and Terra (`gpt-5.6-terra` is the
GPT-5.6 tier). `gpt-6-sol`
and `gpt-6-luna` are registered with standard, cached, batch, long-context (above 272K input
tokens), and fast pricing. They take efforts `none` to `max` (no `minimal`) and reason at
`medium` when no effort is sent. They take sampling parameters (`temperature`, `top_p`,
logprobs) only at `none`, so a request without an effort, which runs at `medium`, loses them:
pass `thinking_effort="none"` to sample. Tool calls go at any effort.

Both passed every probe live on 2026-09-25 through Chat Completions (report `20260925T013106Z`),
and again on 2026-10-02 through the Responses API. See the model pages for
[Sol](https://developers.openai.com/api/docs/models/gpt-6-sol) and
[Luna](https://developers.openai.com/api/docs/models/gpt-6-luna).

### Recorded live baseline

Every OpenAI model then in the inventory passed every scenario on 2026-10-02, through the Responses
API (`scripts/probe_models.py --suite full`, report `20261002T041947Z`: 77 of 77), Astra and
GPT-6.1 Sol with tools for the first time. The OpenAI live checks
(`pytest -m live_api tests/integration -k openai`: system prompt merging, a plain Pydantic
`output_schema`, a parallel tool-call replay, complete and streamed, thinking on and off, and a
4xx under a cost cap) passed 6 of 6, in three runs. On 2026-12-22, with `openai` 3.74, the
GPT-6.3, 6.2 and 6.1 Terra probes passed 28 of 28, and the live checks passed again.

| Model | Plain | Tools | Structured | JSON Mode | Stream | Thinking | Notes |
|---|---|---|---|---|---|---|---|
| `gpt-6.3-astra` | Pass | Pass | Pass | Pass | Pass | Pass | 2026-12-22, `vision` too. |
| `gpt-6.2-astra` | Pass | Pass | Pass | Pass | Pass | Pass | 2026-12-22, `vision` too. |
| `gpt-6.2-sol` | Pass | Pass | Pass | Pass | Pass | Pass | 2026-12-22, `vision` too. |
| `gpt-6.1-terra` | Pass | Pass | Pass | Pass | Pass | Pass | 2026-12-22, `vision` too. |
| `gpt-6-astra` | Pass | Pass | Pass | Pass | Pass | Pass | Uses `thinking_effort="low"` in probes. |
| `gpt-6.1-sol` | Pass | Pass | Pass | Pass | Pass | Pass | Uses `thinking_effort="low"` in probes. |
| `gpt-6-sol` | Pass | Pass | Pass | Pass | Pass | Pass | Uses `thinking_effort="low"` in probes. |
| `gpt-6-luna` | Pass | Pass | Pass | Pass | Pass | Pass | Uses `thinking_effort="low"` in probes. |
| `gpt-5.5` | Pass | Pass | Pass | Pass | Pass | Pass | Uses `thinking_effort="low"` in probes. |
| `gpt-5.4` | Pass | Pass | Pass | Pass | Pass | Pass | Uses `thinking_effort="low"` in probes. |
| `gpt-5.4-mini` | Pass | Pass | Pass | Pass | Pass | Pass | Uses `thinking_effort="low"` in probes. |
| `gpt-5.4-nano` | Pass | Pass | Pass | Pass | Pass | Pass | Uses `thinking_effort="low"` in probes. |
| `gpt-4.1` | Pass | Pass | Pass | Pass | Pass | Not probed | Does not reason: no thinking scenario. |

## xAI

Grok reasoning models reason on their own, so `thinking=True` sends nothing more (it raises
`RequestError` on a model that does not reason, such as `grok-4.20-non-reasoning`).
`thinking_effort` applies without it and is sent as `reasoning_effort` where the model documents
one: `low` to `xhigh` on `grok-4.7`, `grok-4.6`, `grok-4.5` (which serves `xhigh` as `high`), and
newer models; `none` to `xhigh` on `grok-4.3` and the reasoning ids retired on 2026-05-15 that xAI
now serves with it (`grok-4-1-fast-reasoning`, for example). `grok-4.20-reasoning` takes no
effort (`RequestError`), nor do the non-reasoning models. The reasoning
models refuse `stop`, `presence_penalty`, and `frequency_penalty`, so those raise `RequestError`
too (`grok-4.20-multi-agent` is the exception: the adapter sends them). `tool_choice` takes a tool's
name. A server tool raises `RequestError` (the adapter does not send them), and documents are
dropped with a warning.

`grok-4.20-multi-agent` takes no client-side tools (`RequestError`) and no `max_tokens` (the
adapter leaves it out); `thinking_effort` picks the number of agents (4 for `low` and `medium`,
16 for `high` and `xhigh`; `thinking=True` alone picks 4), and `agent_count=` sets it directly.
The probes ran it with `agent_count=4`, on `plain` and `stream` only. With no limit on its output, it
is refused under a strict budget or a shared cost ceiling
([Cost Control](cost-control.md#strict-reservations)).

`grok-4.7` (added 2026-09-25) costs $2 input and $6 output per million tokens, and $4 and $12 for
the whole request once the prompt reaches 200k tokens; it has no Batch API. It follows the
current generation's rules above. Grok 4.7 Fast is not on the API. Its probe is in the inventory
but has **no live result**: the 2026-09-25 run stopped at the account's credit limit
([model page](https://docs.x.ai/developers/models/grok-4.7)).

| Model | Plain | Tools | Structured | JSON Mode | Stream | Thinking | Notes |
|---|---|---|---|---|---|---|---|
| `grok-4.20-reasoning` | Pass | Pass | Pass | Pass | Pass | Auto | `thinking_effort` raises `RequestError`. |
| `grok-4.20-non-reasoning` | Pass | Pass | Pass | Pass | Pass | Not probed | Standard non-reasoning configuration. |
| `grok-4.20-multi-agent` | Pass | Not probed | Not probed | Not probed | Pass | `agent_count=4` | Custom client tools are not enabled for this model. |
| `grok-4-1-fast-reasoning` | Pass | Pass | Pass | Pass | Pass | Auto | Retired 2026-05-15; served by `grok-4.3`, which takes `thinking_effort`. |
| `grok-4-1-fast-non-reasoning` | Pass | Pass | Pass | Pass | Pass | Not probed | Retired 2026-05-15; served by `grok-4.3` at effort `none`, and takes no `thinking_effort` here. |

## Gemini

Gemini probes use the current Gemini generate-content provider path. Live API-only models
need separate provider support.

Multi-tool agents work: the adapter sends the results of a turn's *parallel* tool calls in one
`user` content, with each call's `id` when Gemini gave one, and replays the model's turn as Gemini
sent it, after `complete()` and after a stream. The live check
(`pytest tests/integration/test_provider_hardening_live.py -m live_api -k gemini`: two parallel
calls and their replay, complete and streamed, thinking on and off, a 4xx under a cost cap)
passed on 2026-12-22 on `gemini-3.1-flash-lite`, and the replay on `gemini-4-hydrogen` too. The
free tier answers many requests with a 503: configure a `RetryConfig`.

### Gemini 4 Neon and Gemini Helium (added 2026-12-22)

`gemini-4-neon` (paid tier) costs $3 input and $15 output per million tokens, and `gemini-helium`
$1.50 and $7.50; cached input costs 5% of input, and batch half. Both have Gemini 4's single
1,048,576-token window and its rules, and think at `low`, `medium`, `high` or `xhigh`; Helium also
at `minimal`. Helium passed every probe live on 2026-12-22
([Neon](https://aistudio.google.com/docs/models/gemini-4-neon),
[Helium](https://aistudio.google.com/docs/models/gemini-helium)).

**From 2027-01-12, Google bills what a Gemini 4 model or Helium writes to its cache at 1.25x the
input rate** ([caching](https://aistudio.google.com/docs/caching)). The price table switches on
that day, but `google-genai` 3.12 reports no count of written tokens, so the toolkit cannot
charge them yet: `Response.cost` will read low on a long new prompt, by up to 25% of its input
part.

### Gemini 4 (added 2026-11-17)

`gemini-4-carbon` (paid tier) costs $4 input and $20 output per million tokens since 2026-12-01;
`gemini-4-hydrogen` costs $1.50 and $7.50. Both
have one 1,048,576-token window for input and output, read text, images, video, audio, and PDF,
always think (`low`, `medium`, `high`, the default being `medium` on Carbon and `high`
on Hydrogen, which also takes `xhigh`; neither takes `minimal`), ignore sampling parameters, and
cache only implicitly. An answer stops at 65,536 tokens a request (32,768 on a plain REST call to
Carbon) with `finish_reason` `CONTINUATION`: the SDK resends it with its continuation
token until it ends, from google-genai 2.30.1 (the `gemini` extra asks for 3.3), so `max_tokens` can
go up to the window. Each request of such a chain reads the prompt again and is billed for it.
Hydrogen passed five of its seven probes live on 2026-12-22, tools included, before the free tier's
quota ran out; Carbon has no live result. `gemini-4-argon` shut down on 2026-12-15, and Carbon
answers the projects that still call it, at its price
([thinking](https://aistudio.google.com/docs/thinking),
[long decode](https://aistudio.google.com/docs/long-decode)).

Google moved these pages to `https://aistudio.google.com/docs/` in 2026-11; the old
`ai.google.dev` addresses redirect. Since 2026-12-01, `gemini-2.5-pro` is answered by
`gemini-3.8-flash` and `gemini-2.5-flash` by `gemini-3.5-flash-lite`, each billed at its new
model's rates (the price table follows the date). The adapter still sends them a thinking budget:
live on 2026-12-22, `gemini-2.5-flash` took a budget, a level and neither. `gemini-3.5-flash` is
answered by `gemini-3.6-flash` and priced as it. `gemini-3-pro-preview` and
`gemini-3.1-flash-lite-preview` are shut down (404), and `gemini-3.1-flash-lite` shuts down on
2027-05-07 ([deprecations](https://aistudio.google.com/docs/deprecations)).

Thinking follows each model's documented controls. On Gemini 3, `thinking_effort` is the
thinking level and applies without `thinking=True`: `low`, `medium`, and `high` on the 3.8 and
3.7 Flash, 3.1 Pro, and newer models; also `minimal` on the 3.6 and 3.5 Flash, 3.5 and 3.1
Flash-Lite, and 3 Flash. `thinking=True` asks for thought summaries
and, without an effort, thinks at `high`; a `thinking_budget` is ignored with a warning. On Gemini
2.5, the effort becomes a thinking budget (2,048, 5,000, or 10,000 tokens), and a
`thinking_budget` must be in the model's documented range: 128 to 32,768 on 2.5 Pro, 0 to 24,576
on 2.5 Flash, and 0 or 512 to 24,576 on 2.5 Flash-Lite (`-1`, Gemini's dynamic budget, is sent as
it is; any other negative value raises `RequestError`). The `web_search` and `code_execution`
server tools are sent as `google_search` and `code_execution`; a server tool with a config raises
`RequestError`. The SDK always sends through `httpx2`, so it never re-sends a request on its own,
and on API version `v1`, Google's stable one; `gemini-3.1-pro-preview` and
`gemini-3-flash-preview` are served on `v1beta` only and go there, and so does
`gemini-2.5-flash-lite`, which refuses to think on `v1` (400, live 2026-12-22). The version is set
in code, so `GOOGLE_GENAI_API_VERSION` changes nothing.

| Model | Plain | Tools | Structured | JSON Mode | Stream | Thinking | Notes |
|---|---|---|---|---|---|---|---|
| `gemini-helium` | Pass | Pass | Pass | Pass | Pass | Pass | 2026-12-22, `vision` too. |
| `gemini-4-hydrogen` | Pass | Pass | Pass | Pass | Pass | Not run | 2026-12-22; the quota ran out before thinking and vision. |
| `gemini-3.6-flash` | Pass | Not run | Pass | Pass | Not run | Not run | 2026-12-22; 503 on the tools probe. |
| `gemini-3.5-flash-lite` | Pass | Pass | Pass | Pass | Pass | Pass | 2026-12-22, `vision` too. |
| `gemini-3.1-flash-lite` | Pass | Pass | Pass | Pass | Pass | Pass | 2026-12-22, `vision` too; two scenarios passed on the second run, after a 503. |
| `gemini-3.1-pro-preview` | Pass | Pass | Pass | Pass | Pass | Pass | Some calls can be slow; one plain probe took about 127 seconds. |
| `gemini-3.1-flash-live-preview` | Unsupported | Not probed | Not probed | Not probed | Unsupported | Not probed | Rejected for `generateContent`; likely needs Gemini Live API support. |
| `gemini-3-flash-preview` | Pass | Pass | Pass | Pass | Pass | Pass | Requires a larger output budget than the smoke default. |
| `gemini-2.5-flash-lite` | Pass | Pass | Pass | Pass | Pass | Pass | 2026-12-22, `vision` too. Requires `thinking_budget >= 512`. |

## Anthropic

### Claude Opus 5.6 and Sonnet 5.6 (added 2026-12-22)

`claude-opus-5-6` costs $4 input and $20 output per million tokens, with batch at half and fast
mode at $8 and $40; `claude-sonnet-5-6` costs $2 and $10, with no fast mode. Cache reads cost 5%
of input on both. Both have a 1M-token context window and 128K output tokens, and read text,
images, and PDF. They follow the 5.5 models' rules, and both always think: `thinking=False` sends
nothing, the efforts are `low` to `max` (`medium` by default), they take no sampling parameters,
and a forced `tool_choice` raises `RequestError`. Their probes are in the inventory, with **no
live result** yet: the account is out of credit
([Opus](https://platform.claude.com/docs/en/models/opus-5-6/migration-guide),
[Sonnet](https://platform.claude.com/docs/en/models/sonnet-5-6/migration-guide)).

Three API rules to know:

- **The history under a thinking block must not change.** These two models, Fable 5.2 and Mythos
  5.1 and 5.2 answer a 400 when an earlier message, the `system` or the tool list was edited
  since the model thought
  ([prefix checks](https://platform.claude.com/docs/en/build-with-claude/preserved-thinking/prefix-checks)).
  Append `response.to_message()` and add to the end, as the agents do. The `react` knob
  `strip_tools_on_final` empties the tool list on the last turn, so do not set it on these models,
  nor on Opus 5.5, Sonnet 5.5, Haiku 5.5 or Fable 5.1, which may answer the same;
  `final_answer_hint` is safe.
- **An answer that never matched its `output_schema`** ends with `schema_enforcement_failed`. It
  is billed, and its text is no answer: the adapter raises `ResponseError`, which carries the
  usage, and a batch line becomes a `BatchResult` with an `error`.
- **Opus 5.6 needs 30-day data retention** on the account (otherwise a 400).

### Claude Fable 5.2 and Mythos 5.2 (added 2026-11-17)

`claude-fable-5-2` (released 2026-11-09, open to every API account) and `claude-mythos-5-2`
(the same model, for organizations verified through Anthropic's programs) cost $8 input and
$40 output per million tokens, cache reads $0.20 (0.025x input, as on the 5.1 models), batch at
half, and fast mode $16 and $80. Both have a 1M-token context window and 128K output tokens, and
read text, images, and PDF. They always think adaptively (`thinking=False` sends nothing; the
API refuses `disabled`), take the five efforts (`low` to `max`, `high` by default), take no
sampling parameters, and refuse a forced `tool_choice` with `RequestError`. Three API rules the
adapter does not change: the account needs 30-day data retention (otherwise a 400), a thinking
block is bound to the conversation before it (replay the turns unchanged: an edited `system`,
tool list, or earlier message makes the next request a 400), and only these two models read
their thinking blocks (other models drop them). Fable 5.2 is in the probe inventory, with **no
live result** yet. See the
[migration guide](https://platform.claude.com/docs/en/models/fable-5-2/migration-guide).

### Claude Opus 5.5 (added 2026-09-25)

`claude-opus-5-5` is registered with standard, cached, batch, and fast pricing ($4 input and $20
output per million tokens; cache reads cost $0.20, 5% of input). It always thinks: `thinking=False`
sends nothing and the model thinks anyway, and its thinking counts toward `max_tokens`, so leave
room for it. Its effort defaults to `medium`, one level below Opus 5: pass `thinking_effort`
(`low` to `max`) to choose another. It takes no sampling parameters and refuses a forced
`tool_choice` with `RequestError`. Its probes are in the inventory but have **no live result**:
the 2026-09-25 run stopped when the account ran out of credit.
See the [migration guide](https://platform.claude.com/docs/en/models/opus-5-5/migration-guide).

### Claude Sonnet 5.5 and Haiku 5.5 (added 2026-10-17)

Both have a 1M-token context window and 128K output tokens, read text, images, and PDF, think
adaptively by default, take the five efforts (`low` to `max`), and take no sampling parameters.
Their probes are in the inventory, with **no live result** yet.

- `claude-sonnet-5-5` costs $2 input and $10 output per million tokens, as Sonnet 5 does, but
  its cache reads cost $0.10 (5% of input, where Sonnet 5's cost $0.20). Its effort defaults to
  `high`. It refuses a forced `tool_choice` (`"required"` or a name) with `RequestError`, since
  the API answers one with a 400
  ([migration guide](https://platform.claude.com/docs/en/models/sonnet-5-5/migration-guide)).
- `claude-haiku-5-5` costs $0.10 input and $0.50 output per million tokens for a prompt up to
  100,000 tokens, and five times that, on every rate, for a prompt over it; the prompt counts
  its cache reads and writes, and 100,000 itself is priced at the lower rates. Its effort
  defaults to `medium`. It takes a forced `tool_choice`, and then answers without thinking
  ([migration guide](https://platform.claude.com/docs/en/models/haiku-5-5/migration-guide)).

### Recorded live baseline

Anthropic models use top-level `system`, `input_schema` for tools, and native
`output_config` for structured output (`structured_output_mode="prompt"` asks for the JSON in the
system prompt instead). `max_tokens` is required (the `LLM` always sends one).

Thinking follows each model's documented mode. The models that think adaptively (the Claude 5
family, Mythos Preview, Opus 4.8, 4.7, and 4.6, Sonnet 4.6) get
`{"type": "adaptive", "display": "summarized"}` on `thinking=True`, and `thinking=False` sends
nothing, so a model that thinks by default keeps doing so; `thinking_effort` goes in
`output_config.effort` (`low` to `max`; no `xhigh` on Mythos Preview and the 4.6 models) and
applies without `thinking=True`. The older models (Opus, Sonnet, and Haiku 4.5, and the Claude 4
models before them) take a budget: an effort or a `thinking_budget` (at least 1,024 tokens) turns
thinking on, and the budget is added to `max_tokens`. The newer models take no sampling
parameters: their `temperature` is dropped (the `LLM` always sends one) and `top_p` or `top_k`
raise `RequestError`; the 4.6 and older models accept them. `claude-opus-5-6`,
`claude-sonnet-5-6`, `claude-opus-5-5`, `claude-sonnet-5-5`, `claude-fable-5-2`, `claude-mythos-5-2`, `claude-fable-5-1`, and
`claude-mythos-5-1` refuse a forced `tool_choice`
(`"required"` or a name) with `RequestError`.
The `web_search` and `code_execution` server tools are sent as `web_search_20250305` and
`code_execution_20250825`. A turn's tool results go back in one `user` message, and an assistant
turn is replayed as Claude sent it, thinking signatures included.

`claude-opus-4-7` rejects `temperature`; the provider drops temperature for this model.
Its tool probe still fails because the model repeatedly returned a malformed tool call
with only `{"a": 2}` where the schema required both `a` and `b`.

| Model | Plain | Tools | Structured | JSON Mode | Stream | Thinking | Notes |
|---|---|---|---|---|---|---|---|
| `claude-opus-4-7` | Pass | Fail | Pass | Pass | Pass | Not probed | Tool call omitted required argument `b`. |
| `claude-sonnet-4-6` | Pass | Pass | Pass | Pass | Pass | Not probed | Native structured output passed. |
| `claude-haiku-4-5` | Pass | Pass | Pass | Pass | Pass | Not probed | Native structured output passed. |
| `claude-opus-4-6` | Pass | Pass | Pass | Pass | Pass | Not probed | Native structured output passed. |
| `claude-opus-4-5` | Pass | Pass | Pass | Pass | Pass | Not probed | Native structured output passed. Retires on 2027-01-22. |
| `claude-sonnet-4-0` | Pass | Pass | Not probed | Pass | Pass | Not probed | Retired: its snapshot `claude-sonnet-4-20250514` answers 404 since 2026-06-15, and it has no price here (`UnpricedModelError` in a `Flow` or `Agent` run). Native structured output was disabled; JSON mode passed. |

## Meta

The `muse-spark-*`, `muse-wonder-*` and `muse-ember-*` models run on the Meta Model API (`https://api.meta.ai/v1`, key from
`MODEL_API_KEY`). Meta ships no SDK, so the adapter drives the `openai` SDK's Responses
API — install the `meta` extra. It is the surface Meta recommends for agents: each response
carries the model's reasoning encrypted, and appending `response.to_message()` to the
conversation replays it on the next call, so tool loops keep their chain of thought.
Requests are stateless (`store: false`); nothing is kept on Meta's side.

What differs from other providers:

- Muse Wonder (`muse-wonder-1.0`, preview, $4 and $20 per million tokens) and Muse Ember
  (`muse-ember-1.0`, $0.10 and $0.50, three times that for a request over 200K input tokens),
  added 2026-11-17, and Muse Ember 1.1 (`muse-ember-1.1`, $0.07 and $0.35 at every length),
  added 2026-12-22, follow Muse Spark's rules with every effort, and reason at `"max"` when no
  effort is sent ([Wonder](https://dev.meta.ai/docs/muse-wonder),
  [Ember](https://dev.meta.ai/docs/muse-ember)): pass a `thinking_effort` to spend less. A turn's
  reasoning is replayed only to a model of its own family. All three passed every probe live on
  2026-12-22.
- Every Muse model always reasons. `thinking_effort` (`"minimal"`, `"low"`, `"medium"`, `"high"`,
  `"xhigh"`, and `"max"` from `muse-spark-1.3` on) applies without `thinking=True`;
  `"none"` raises `RequestError`, since Meta answers it with a 400. `thinking=True` asks for
  reasoning summaries, which Meta does not produce on every call.
- Reasoning tokens count toward `max_tokens`. A budget that is too small ends the call with
  `stop_reason == "max_output_tokens"` and little or no text.
- `tool_choice` accepts only `"auto"`. `"none"` sends the request without tools; forcing a
  tool (`"required"` or a name) raises `RequestError` (a `ValueError`) before any call.
- `output_schema` is sent non-strict: Meta constrains the output to the schema either way,
  while strict mode would reject a plain Pydantic schema. Recursive schemas are rejected.
- `stop` is not supported, and `logprobs=True` raises `RequestError` (Meta answers it with a
  400). Meta tunes the model for `temperature=1.0`; the `LLM` default is `0.0`, so pass
  `temperature=1.0` unless you need otherwise.
- Built-in `web_search` is supported (billed by Meta per query, so metering treats the cost
  as unknown); `code_execution`, or a server tool with a config, raises `RequestError`. There is
  no batch API.
- A failure Meta reports inside a response or a stream gets the HTTP status its error table gives
  the code; a code outside the table, or none, raises `ResponseError`. A failed response's usage
  is kept on the error (`ProviderError.usage`) and settled by the meter.
- Text from several assistant messages in one response (for example a note before a web
  search and the answer after it) is joined with a blank line.
- The contributor tiers (`muse-spark-1.3-contributor`, `muse-spark-1.2-contributor`) shut down on
  2026-12-16 and have no price here.
- Meta's backend often answers `503 service_overloaded`; configure `RetryConfig` for
  unattended runs.

Recorded live on 2026-09-13 with `scripts/probe_models.py` (`20260913T040525Z`; the stream
scenario hit a `503 service_overloaded` and passed on rerun, `20260913T040824Z`) and
`pytest -m live_api tests/integration/test_meta_live.py` (6 passed: a priced, stateless
completion, tool-loop reasoning replay, a ReAct agent, a streamed tool turn replayed into a
streamed answer, structured output with JSON mode, `count_tokens`). On 2026-12-22 the Meta checks
of `tests/integration/test_provider_hardening_live.py` passed 4 of 4 on `muse-spark-1.3`.

| Model | Plain | Tools | Structured | JSON Mode | Stream | Thinking | Notes |
|---|---|---|---|---|---|---|---|
| `muse-spark-1.3` | Pass | Pass | Pass | Pass | Pass | Pass | Probes use `tool_choice="auto"`, `thinking_effort="low"`, `temperature=1.0`; no summary was returned in the thinking probe. |
| `muse-wonder-1.0` | Pass | Pass | Pass | Pass | Pass | Pass | 2026-12-22, `vision` too. |
| `muse-ember-1.0` | Pass | Pass | Pass | Pass | Pass | Pass | 2026-12-22, `vision` too. |
| `muse-ember-1.1` | Pass | Pass | Pass | Pass | Pass | Pass | 2026-12-22, `vision` too. |

`muse-spark-1.2` and `muse-spark-1.1` share the adapter and have pricing entries of their own but
were not probed.

## Image Input

Whether a model reads an image sent in a request (`user(["...", image(...)])`), from each
model's own page at its provider, read between 2026-10-05 and 2026-12-22. These come from the
documentation. The inventory lists the `vision` scenario for these models
(`scripts/probe_models.py --suite full --scenario vision`), and it passed live on 2026-12-22 on
the eleven models named at the top of this page.

| Provider | Models | Image input | Source |
|---|---|---|---|
| OpenAI | every inventory model: `gpt-6.3-astra`, `gpt-6.2-astra`, `gpt-6.2-sol`, `gpt-6-astra`, `gpt-6.1-sol`, `gpt-6.1-terra`, `gpt-6-sol`, `gpt-6-luna`, `gpt-5.5`, `gpt-5.4`, `gpt-5.4-mini`, `gpt-5.4-nano`, `gpt-4.1`; also `gpt-5.6`, `gpt-5.6-sol`, `gpt-5.6-terra`, `gpt-5.6-luna`, outside the inventory | yes ("Input modalities: text, image") | `https://developers.openai.com/api/docs/models/<id>` |
| xAI | `grok-4.7`, `grok-4.20-reasoning`, `grok-4.20-non-reasoning`, `grok-4.20-multi-agent`; also `grok-4.6` and `grok-4.5`, outside the inventory | yes ("text, image → text"; JPEG and PNG, up to 20 MiB) | `https://docs.x.ai/developers/models/<id>` (the `grok-4.20` ids are aliases of the `-0309` models) |
| xAI | `grok-4-1-fast-reasoning`, `grok-4-1-fast-non-reasoning` | retired on 2026-05-15; xAI routes them to `grok-4.3`, which reads images | [retirement notice](https://docs.x.ai/developers/migration/may-15-retirement) |
| Gemini | `gemini-4-carbon`, `gemini-4-neon`, `gemini-4-hydrogen`, `gemini-helium`, `gemini-3.8-flash`, `gemini-3.6-flash`, `gemini-3.5-flash-lite`, `gemini-3.1-flash-lite`, `gemini-3.1-pro-preview`, `gemini-3-flash-preview`, `gemini-2.5-flash-lite` | yes (images among the inputs, with video, audio and PDF) | `https://aistudio.google.com/docs/models/<id>` |
| Gemini | `gemini-3.1-flash-live-preview` | through the Live API only, which no adapter drives | its model page |
| Anthropic | `claude-opus-5-6`, `claude-sonnet-5-6`, `claude-fable-5-2`, `claude-opus-5-5`, `claude-sonnet-5-5`, `claude-haiku-5-5`, `claude-opus-4-7`, `claude-sonnet-4-6`, `claude-opus-4-6`, `claude-haiku-4-5`, `claude-opus-4-5` (retires 2027-01-22); also `claude-fable-5-1`, outside the inventory | yes ("Text and images → text") | `https://platform.claude.com/docs/en/models/<name>/overview` |
| Anthropic | `claude-sonnet-4-0` | retired on 2026-06-15: requests fail | [model deprecations](https://platform.claude.com/docs/en/about-claude/model-deprecations) |
| Meta | `muse-spark-1.3`, `muse-wonder-1.0`, `muse-ember-1.0`, `muse-ember-1.1` | yes ("Text, image, video, audio*, PDF"; up to 50 images a request) | [models](https://dev.meta.ai/docs/models), [image understanding](https://dev.meta.ai/docs/image-understanding) |

Every adapter sends a user turn's images to its provider. The xAI adapter takes JPEG and PNG, the
types Grok reads: an image given inline (bytes, base64, a `data:` URL) of any other type, by its
bytes, raises `RequestError` before sending, and a web URL is left to xAI. It sends no
documents. A model whose page lists no image input gets the provider's error for an image.

## Image Models

`LLM.generate_image()` and the hosted `image_generation()` tool ([Image Generation](images.md)).
Live checks of 2026-10-03 (front I; `scripts/probe_images.py` and the I03/I04 checks in
`blackboard/tasks/`), and of 2026-12-22 for Muse Image 2, every image at the cheapest quality:

| Provider | Model | Result |
|---|---|---|
| OpenAI | `gpt-image-2.5-flare` | ✅ generation (16:9 → 1360x768, 110 image tokens, $0.0034), edit (1,032 image input tokens), `n=2`, WebP, arbitrary sizes; `usage` reported |
| OpenAI | `gpt-image-2.5-sunburst`, `gpt-image-2` | ✅ generation; `usage` reported (196 image tokens at low 1024x1024) |
| OpenAI | a chat model (`gpt-5-nano` then) + `image_generation()` | ✅ an image in the turn, priced from `tool_usage.image_gen` at `gpt-image-2.5-flare`'s rates; the next turn edits it statelessly (the image goes back as an input image); streamed, the finished image as an event |
| Meta | `muse-image-2.0` | ✅ generation at 512 and at 3:2 ($0.01 each), edit of two images (3:2 → 1248x832). Several input images go as `image[0]`, `image[1]`: the `image[]` of Meta's own guide answers 400 |
| Meta | `muse-image-1.0` | ✅ generation ($0.01), edit (one image), `complete` with the image, the next turn by reference; `size` sets only the ratio |
| Gemini | `gemini-nano-banana-3`, `gemini-3.1-flash-image`, `-flash-lite-image`, `gemini-3-pro-image` | not run: the project's key is on the free tier, where the image models have no quota (429, `limit: 0`) |
| xAI | `grok-imagine-image-2.0`, `grok-imagine-image` | not run: the account has no credits |

## Current Gaps

- `gemini-3.1-flash-live-preview` needs the Gemini Live API, which no adapter drives, so it is
  not supported.
- `claude-opus-4-7` returned incomplete tool arguments in repeated live probes, although the
  adapter sends the expected schema.
- The prepared live checks (`tests/integration/test_provider_hardening_live.py`) of the
  per-model thinking rules above have run live for OpenAI, Gemini and Meta (2026-12-22), not for
  Anthropic and xAI, whose accounts are out of credit.
- Gemini's cache writes, billed from 2027-01-12, are not counted (above).
- OpenAI's reasoning guide says reasoning summaries may require a verified organization; what
  `thinking=True` gets without one has not been seen. (A batch on `/v1/responses`, read back at
  the batch rates, and an assistant turn rebuilt from its fields both passed live on
  2026-10-02.)
- Image generation on Gemini and xAI is built from their documentation and SDK types, and proven
  against the real SDKs on loopback only: the live run waits for a paid Gemini project and xAI
  credits. Partial images in a stream are not guaranteed: one live run got one, another none.
- The results above are only as current as the last probe run: SDK upgrades, provider API
  changes, and inventory changes call for a new full run.
