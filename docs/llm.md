# LLM Facade

## Reusable system prompts

The LLM core accepts model-visible strings and does not depend on toolkit prompt objects:

```python
from ai_arch_toolkit import LLM, load_prompt

template = load_prompt("prompts/reviewer.prompt.yaml")
rendered = template.render(language="Python")

llm = LLM("gpt-4.1-mini")
response = llm.complete_sync("Review this change.", system=rendered.text)
```

Prompt `layout` controls the input text. `output_schema`/`json_mode` control the model
response; these are independent settings.

The `LLM` class is the single interface to all providers. The model prefix auto-routes to the right adapter:

```python
from ai_arch_toolkit import LLM

llm = LLM("claude-sonnet-5")  # → Anthropic
llm = LLM("gpt-4o")                    # → OpenAI
llm = LLM("gemini-3.7-flash")          # → Gemini
llm = LLM("grok-4.3")                  # → xAI
llm = LLM("muse-spark-1.3")            # → Meta
```

See [Model Compatibility](model-compatibility.md) for per-provider support and [Getting Started](getting-started.md#multi-provider-support) for routing/`base_url` details (local OpenAI-compatible servers, forcing an adapter, etc.).

Every call starts from the `LLM`'s defaults: `temperature=0.0`, `max_tokens=4096`, and any other
keyword argument given to the constructor (a provider parameter such as `top_p`); a call's own
keyword arguments override them. Most options that the adapter knows and the model does not take
raise `RequestError`. A few are left out instead, such as `thinking_budget`, with a warning, and
`temperature` or `logprobs`, with none. A name that the adapter does not know is ignored with a warning, because the options
of a call also go to its fallbacks, which may be of another provider. So a misspelt option
(`max_tokenz=500`) does not stop the call: watch for the warning.

`timeout=` is the SDK client's request timeout, in seconds. A Gemini call has no time limit unless
you give one. An `LLM` holds its provider's SDK client, which its async calls share, so build one and reuse it
(the sync wrappers run each call on a new event loop and rebuild the client for it). The client
is built on the first call, inside its event loop, so an `LLM` can be built anywhere: in a worker
thread, or before any loop runs.
`await llm.close()` (or `llm.close_sync()`) closes the client, and those of the fallbacks built from model names;
`async with LLM(...) as llm:` (or `with` in sync code) closes it on exit.

---

## Core methods

```python
# Simple completion
response = await llm.complete("What is 2+2?")
response = await llm.complete(messages, system="You are helpful.")

# With tools
response = await llm.complete(messages, tools=my_tool_group)

# Structured output (Pydantic model or OutputSchema)
response = await llm.complete(messages, output_schema=MyModel)
response.parsed  # → MyModel instance

# Thinking (each model's rules: see "Extended thinking" below)
response = await llm.complete(messages, thinking=True, thinking_effort="high")
response.thinking  # → tuple of ThinkingBlock

# JSON mode
response = await llm.complete(messages, json_mode=True)

# Streaming (text chunks)
async for chunk in llm.stream(messages):
    print(chunk, end="")

# Streaming (structured events)
async for event in llm.stream_events(messages, tools=tools):
    match event.kind:
        case "text": print(event.text, end="")
        case "thinking": print(f"[thinking] {event.thinking.text}")
        case "tool_call_delta": print(event.tool_call_delta.input_json, end="")  # a call being written
        case "tool_call": print(f"[tool] {event.tool_call.name}")
        case "image": save(event.image)  # a drawn image; event.partial for a preview

# Image generation, with an image model (see Image Generation)
response = await LLM("gpt-image-2.5-flare").generate_image("A red lighthouse", aspect_ratio="16:9")
response.images  # → tuple of GeneratedImage(data, media_type, revised_prompt)

# Sync versions
response = llm.complete_sync("Hello")
for chunk in llm.stream_sync("Hello"):
    print(chunk, end="")
for event in llm.stream_events_sync("Hello"):   # sync rich events (SyncRichStreamResponse)
    ...
```

A stream that breaks raises from the loop, after the text that came; nothing is asked again once a
text was read. An OpenAI-compatible server may leave out the finish reason or the closing `[DONE]`.
An answer that ends with neither, and without the token counts sent after it, was cut:
`ResponseError`. So was one of Claude that ends with neither its stop reason nor an event after its
last block, also in a long `complete()`, which goes by stream. A stream that a compatible server
compresses cannot be checked, and one of Gemini is not: half an answer then counts as whole.

A cut answer goes to the `fallback` when nothing of it was read yet; `retry=` does not ask for it
again, because it may have been billed. In a budget it counts at the most it could have cost, as a
dropped connection does: lower `max_tokens`, or raise the limit, if that stops a run.

### Streaming into a caller

`llm_events_to(sink)` binds a sink for the code inside it: each `llm.complete` made there runs on
the stream path and hands every `StreamEvent` to `sink(event, call_id)` as it arrives, and returns
the same `Response` (D54). A flow being iterated binds one around each step, which is how
`flow.iter()` and `agent.iter()` deliver the model's text as it is made. The binding follows the
context into the tasks started inside it and the threads that copy it (`asyncio.to_thread`), not
into a plain `threading.Thread`; `llm_events_to(None)` unbinds.

```python
from ai_arch_toolkit.core import llm_events_to

with llm_events_to(lambda event, call: print(event.text, end="") if event.kind == "text" else None):
    response = await llm.complete("Write a haiku.")   # printed as it streams; same Response
```

The messages argument is a string (one user message) or a list of message dicts, and a message's content is `Content` — a string or a multimodal list. See [Content & Messages](content.md).

`system=` never replaces the `system()` messages in `messages`, or the other way round: Anthropic, Gemini and xAI receive one system prompt with `system=` first and the `system()` messages after it, separated by a blank line, while the OpenAI and Meta adapters send `system=` as the Responses API's `instructions` (from GPT-6.2 on, and for an OpenAI model not listed, as a `developer` message that opens the input) and keep each `system()` message at its position — batch requests included. An OpenAI-compatible server (Chat Completions) gets `system=` as a leading system message, and each `system()` message at its position.

A system message's content is text: a string, or a list of strings and `cache()` parts, joined by a blank line. The Anthropic adapter keeps a `cache()` part's cache marker, sending the system prompt as text blocks, so a long system prompt can be cached; the other adapters send its text. An image or a document in a system message raises `RequestError` — send it in a user message.

---

## Response

Every LLM call returns a `Response`:

```python
response.text           # answer text
response.tool_calls     # tuple of ToolCall(id, name, input); every id is non-empty and unique
response.thinking       # tuple of ThinkingBlock (extended thinking)
response.images         # tuple of GeneratedImage(data, media_type, revised_prompt): drawn images
response.parsed         # structured output (if output_schema used)
response.parse_error    # why the answer does not fit the output_schema; "" when it does (see Structured output)
response.usage          # Usage(input_tokens, output_tokens, cache_write_tokens, cache_write_1h_tokens, cache_read_tokens, image_*)
response.cost           # exact provider cost when reported, otherwise estimated USD
response.provider_cost  # exact provider-reported USD, or None
response.stop_reason    # the provider's own value: "end_turn" (Anthropic), "completed" (OpenAI, Meta), "stop" (OpenAI-compatible servers), etc.
response.model          # actual model used
response.citations      # tuple of Citation (web search results)
response.attempts       # tuple of Attempt (retry/fallback history)
response.has_tool_calls # bool shorthand
response.to_message()   # convert to assistant message dict
```

The `Usage` counters are disjoint. `input_tokens` contains non-cached input only;
add `cache_read_tokens` and `cache_write_tokens` to obtain total input. This keeps cache
reads/writes from being charged again at the regular input rate. `output_tokens` includes
billable reasoning/thinking tokens when a provider reports them separately. An image model's
image tokens are counted apart, in `image_input_tokens` and `image_output_tokens`, and
`image_count` counts the images of a provider that bills per image ([Image Generation](images.md)).
`Usage` objects add up with `+`.

---

## Provider errors

All normalized failures inherit `ProviderError` and carry a typed `delivery` disposition:
`"not_sent"`, `"unbilled"`, or `"indeterminate"`. Retry decisions use the error type and HTTP status;
billing uses delivery. The base constructor requires `delivery=`.

| Error | Existing handler remains valid | Detail |
|---|---|---|
| `RequestError` | `ValueError` | Refused before anything was sent (`not_sent`): common validation, a model rule of the adapter, or the SDK's own checks |
| `UnpricedModelError` | `RequestError` | A metered call to a model without a price ([Pricing](pricing.md#unpriced-models-under-a-meter)) |
| `APIError` | `APIError` | Retains `status_code` and `body`; `unbilled` or `indeterminate` by provider (below) |
| `RateLimitError` | `APIError` | Retains `retry_after`; `unbilled`, with two exceptions (below) |
| `TransportError` | `ConnectionError` | No usable HTTP response; `not_sent` when connecting failed, else `indeterminate` |
| `ProviderTimeout` | `TimeoutError` | Provider I/O timeout; `not_sent` when connecting timed out, else `indeterminate` |
| `ResponseError` | `ProviderError` | An unusable successful response or stream, or a failure reported without a status (`indeterminate`) |

The default fallback family is `(ProviderError,)`. `RequestError` remains terminal: retrying the
same invalid request is not a recovery. Caller cancellation propagates. After the first stream
item is visible, both retry and fallback are disabled. `complete` delivers only its final result.
See [failed-call cost accounting](safety.md#failed-llm-calls) for the cost table and bounded uncertainty.

Each adapter builds its request before the call is admitted, so a request it refuses (an option
the model does not take, for example) raises `RequestError` without opening a metered operation.
No SDK, HTTP-library, or gRPC exception leaves an adapter: each maps to the types above, and the
adapter knows whether the request reached its transport. `delivery` follows each provider's
documented billing:

| Provider | Error response | Transport failure after sending |
|---|---|---|
| Anthropic | `unbilled` ("failed requests aren't charged") | `indeterminate` (a client timeout is billed) |
| Gemini | `unbilled` for 400 and 500, else `indeterminate` | `indeterminate` |
| OpenAI | `indeterminate` (billing of errors is not documented) | `indeterminate` |
| xAI | `indeterminate` (a request that breaks its usage guidelines is billed) | `indeterminate` |
| Meta | `indeterminate` (failed requests "may still incur charges") | `indeterminate` |

An OpenAI-compatible server follows the OpenAI row. A 429 is
`unbilled`, inside a stream too. Two are `indeterminate`: one that an OpenAI-compatible server
reports inside a 200 answer, and one that Gemini answers after the first part of a long answer. Any other error that arrives inside a stream is `indeterminate`.
xAI's gRPC transport does not say whether a failed connection sent the request, so its
`TransportError` and `ProviderTimeout` are always `indeterminate`.
When a failed response reports its usage (Meta's `response.failed`), the error carries it as
`ProviderError.usage`; `Response.attempts` records it and a meter settles the failure at that
usage's price.

---

## Fallback chains

```python
from ai_arch_toolkit import LLM, ProviderError

llm = LLM(
    "claude-opus-5",
    fallback=["claude-sonnet-5", "gpt-4o"],
    fallback_on=(ProviderError,),  # default; includes HTTP and transport errors
)

# If Opus fails → tries Sonnet → tries GPT-4o
# response.attempts records what happened at each step
```

A string fallback routes by its own model name (a recognizable model fails over to its own provider; a bare tag inherits the parent's connection, and so does an open model such as `gpt-oss:20b` when the parent has a `base_url`) and keeps the parent's `timeout`. It does not take over the parent's `max_tokens`, `temperature` or `retry`: it has the defaults of a new `LLM`, so a parent with `max_tokens=9000` has a fallback that stops at 4,096. Pass an `LLM` to choose them: `fallback=LLM("gpt-4o", max_tokens=9000, retry=True)`. An option given in the call itself (`llm.complete(..., max_tokens=9000)`) goes to every fallback. A fallback whose model does not take the request (an effort it has no name for) is passed over for the next one, with a note on the error that is raised if none answers; one a meter cannot price stops the call. `Response.attempts` includes every physical attempt, including failed intermediate fallback models and their retries. A candidate reachable through more than one chain is tried once. Async middleware surrounds the whole chain. `AdmissionDenied` is terminal even with `fallback_on=(Exception,)`.

---

## Retry

```python
from ai_arch_toolkit import RetryConfig

llm = LLM(
    "claude-sonnet-5",
    retry=RetryConfig(
        max_retries=3,
        base_delay=1.0,      # exponential backoff
        max_delay=60.0,
        retry_on_status=(429, 500, 502, 503, 504, 529),
    ),
)
```

The adapters disable retry loops built into the provider SDKs. `RetryConfig`
is therefore the single retry owner: every attempt is metered and appears in
`Response.attempts`. `max_retries=N` means at most `N + 1` physical attempts
for that `LLM`. Retries are opt-in; omitting `retry=` performs one attempt, and
`retry=True` uses the `RetryConfig()` defaults, the values shown above.
Besides the statuses in `retry_on_status` and rate limits, a request that got no
HTTP response — a refused or dropped connection, a timeout — is retried: the
adapters raise `TransportError` or `ProviderTimeout`, which also trigger fallbacks and remain
catchable as `ConnectionError` or `TimeoutError`.

When a 429 says how long to wait (`Retry-After`), that wait is used, up to `max_delay`. The other
statuses, and xAI, wait by the backoff. A provider that asks for five minutes is called again after 60 seconds with the default. Raise
`max_delay` to obey a longer wait.

Fallbacks supplied as `LLM` objects use their own retry configuration, so pass
configured instances when fallback models should retry too.

For streaming, provider I/O starts when iteration begins. A retry or fallback is
safe only before the first chunk/event becomes visible to the caller; after that
boundary an error is surfaced without replay, avoiding duplicated or spliced
output. Budget admission and the call reservation still happen when
`stream()` / `stream_events()` creates the stream object; the call counts once
the first provider attempt starts. If async middleware changes the request's
metering facts (tools, `max_tokens`, injected content), the reservation is
replaced before that attempt, so admission and pricing see the request as sent;
a budget that denies the rewritten request raises `AdmissionDenied` without
calling the provider. A stream that is let go before it is iterated, or that
middleware rejects before the provider is called, releases its reservation and
records no attempt.

Fully consuming a stream closes its provider iterator automatically. If the
consumer may stop early, use the async context manager (or call `await
stream.aclose()`) so provider resources are released immediately and the partial
response is recorded as abandoned:

```python
async with llm.stream(messages) as stream:
    async for chunk in stream:
        if enough(chunk):
            break
```

---

## Limiting concurrent inference

To cap how many `complete()` calls hit the model at once across a whole run
(protecting a local GPU or staying under a provider's concurrency limit), wrap
the run in `inference_limit(n)`:

```python
from ai_arch_toolkit import inference_limit

with inference_limit(2):            # ≤ 2 concurrent inferences, across all nested agents
    result = agent.run_sync(task)
```

It is a global, run-scoped, opt-in cap (default: unlimited). See
[Concurrency & Throttling](concurrency.md) for the full model and how it differs
from `Flow(max_parallelism=...)`. A streaming call holds a slot only until its first
item arrives, since the rest of its lifetime follows the caller's consumption.

---

## Messages, images and documents

A message's content is text, or a list of text, `image()`, `document()` and `cache()` parts. An
image or a document is given as bytes, base64, a `data:` URL or a web address, and goes to each
provider in the form it takes:

| Content | Anthropic | OpenAI, Meta | Gemini | xAI | OpenAI-compatible |
|---|---|---|---|---|---|
| Document as bytes, base64 or `data:` URL | ✅ | ✅ | ✅ | left out, with a warning | ✅ |
| Document by web address | ✅ | ✅ | ✅ | left out, with a warning | `RequestError` |
| Image or document in a tool result | ✅ | ✅ | ✅ Gemini 3 and later | `RequestError` | `RequestError` |

An image's type is read from its bytes, whatever `media_type` says. Where a tool result takes text
only, send the image in a user message after it. A part that is none of these (another library's
block) raises `RequestError`, and half of a surrogate pair, which no request can carry, is replaced
by `\ufffd`.

The table is about messages you write. `ToolGroup`, `run_tools()` and the agents send what a tool
returns as text, so an image a tool returns reaches the model as a few words of JSON
(`[{"source": "<4096 bytes>", "media_type": "image/png"}]`), and the model does not see it. To show
it, let the tool return the file's path or address, and send the image in a user message.

---

## Token counting

Provider-accurate counts from the provider's token-counting endpoint (Anthropic, Gemini, OpenAI,
and Meta; the xAI adapter and OpenAI-compatible servers raise `NotImplementedError`; the Gemini API
counts messages only, so a system prompt and tools are counted there as text):

```python
token_count = await llm.count_tokens(messages, system="...", tools=tools)
# or sync:
token_count = llm.count_tokens_sync(messages)
```

For fast estimates that never call the provider, use the local heuristics:

```python
from ai_arch_toolkit import (
    count_tokens_local, count_tokens_local_batch, chars_to_tokens, tokens_to_chars,
)

count_tokens_local("some text", model="gpt-4o")        # estimated tokens
count_tokens_local_batch(["a", "b", "c"])              # summed estimate
chars_to_tokens(4000)                                  # rough char→token
tokens_to_chars(1000)                                  # rough token→char
```

These are approximations: the first two count with `tiktoken` (the `tokens` extra) and scale by a
per-family correction factor (`correction=` overrides it), the last two assume about 4 characters
per token (`chars_to_tokens` also applies the factor of its `model=`). Use them for pre-flight
budget checks, not billing.

To check a count against the model's limits before sending, read them from the
[Model Catalog](model-catalog.md) (`model_catalog.get(model).context_window`, or the input and
output limits where the provider gives them apart). The `LLM` never reads the catalog: the
adapter alone decides what happens to an option that a model does not take.

---

## Batch API

For high-volume, non-interactive workloads, submit many requests as a single batch (cheaper and higher-throughput on providers that support it — **Anthropic, OpenAI**, and OpenAI-compatible servers that have a Batch API; Gemini, xAI and Meta raise `NotImplementedError`).

```python
from ai_arch_toolkit import LLM, BatchRequest, user

llm = LLM("claude-sonnet-5")

requests = [
    BatchRequest(messages=[user("Summarize the French Revolution.")], custom_id="job-1"),
    BatchRequest(
        messages=[user("Summarize the Industrial Revolution.")],
        custom_id="job-2",
        kwargs={"max_tokens": 1024},
    ),
]

# Submit (a dict with the same fields is taken too)
batch_id = llm.batch_submit_sync(requests)

# Poll
status = llm.batch_status_sync(batch_id)   # provider status string, e.g. "in_progress" / "ended"

# Retrieve when finished — list[BatchResult]
for res in llm.batch_results_sync(batch_id):
    if res.response is not None:
        print(res.custom_id, "→", res.response.text)
    else:
        print(res.custom_id, "ERROR:", res.error)
```

- **`BatchRequest`** — `messages`, plus optional `system`, `tools`, `custom_id`, `kwargs` (e.g. `max_tokens`). `custom_id` ties a request to its result. The messages, the tools and the `output_schema` in `kwargs` take the forms `complete()` takes: text, images and documents, `@tool` functions, a `ToolGroup`, a Pydantic model. An entry of `tools` that is not a tool raises `RequestError`, and nothing is sent.
- **`BatchResult`** — `custom_id`, `response` (a `Response`, or `None` on failure), `error`. A request that failed, or whose answer cannot be read, is one result with its `error`; the others stay. On OpenAI and compatible servers, a line that is not JSON is one too, with an empty `custom_id`; on Anthropic it makes the whole call raise.
- Ask for the results once the status is `"completed"` (OpenAI) or `"ended"` (Anthropic). Before
  that, OpenAI's `batch_results()` is an empty list, as it is for a batch refused whole, with the
  reason or the status in the log; Anthropic's raises.
- An answer in a batch is not checked against its `output_schema`, which whoever reads the results
  may not have: `Response.parsed` is `None`. Read the text yourself:
  `WeatherReport.model_validate_json(res.response.text)`.
- Async equivalents: `batch_submit()`, `batch_status()`, `batch_results()`.
- A batch goes straight to the provider's batch endpoint. Middleware, `retry=`, fallbacks, and the
  `LLM`'s defaults do not apply: each request is built from its own `system`, `tools`, and
  `kwargs`, with `max_tokens=4096` unless its `kwargs` set one. Nor is a batch metered: under a
  budget, the run's own or a `SharedBudget`, `batch_submit()` raises `NotMeteredOperationError`
  unless the run's `RunConfig` sets `allow_unmetered_batch=True`, and a measure-only run lets it
  through unrecorded.

---

## Structured output

Force the LLM to return data matching a schema:

```python
from pydantic import BaseModel
from ai_arch_toolkit import LLM, OutputSchema

class WeatherReport(BaseModel):
    city: str
    temperature: float
    conditions: str

# With a Pydantic model
response = await llm.complete("Weather in Paris", output_schema=WeatherReport)
report = response.parsed  # → WeatherReport(city="Paris", temperature=22.0, ...)

# With OutputSchema (manual JSON Schema)
schema = OutputSchema(
    name="weather",
    schema={"type": "object", "properties": {"city": {"type": "string"}}},
)
response = await llm.complete("Weather in Paris", output_schema=schema)
```

An answer that does not fit is still returned: a turn cut at `max_tokens`, or one from a server that
ignores the schema. `response.parse_error` then says what is wrong, and `parsed` holds the plain data
when the text is JSON (`{"name": 3}`, not a `Person`) or `None` when it is not. With a plain
`OutputSchema`, `parse_error` only says that the text is not JSON: nothing compares the data with
the schema, so check it yourself, or pass a model class. Check `parse_error` before using `parsed`:

```python
if response.parse_error:
    raise ValueError(response.parse_error)
```

Anthropic uses native structured output (`output_config`); other providers use their JSON-schema response formats. `json_mode=True` is the looser "valid JSON, no schema" alternative.

---

## Choosing a tool

`tool_choice` says whether the model may, must or must not call a tool. It goes in any call that
has `tools=`:

```python
response = await llm.complete("Weather in Paris?", tools=[get_weather], tool_choice="get_weather")
```

| `tool_choice` | Meaning |
|---|---|
| left out, or `"auto"` | The model decides |
| `"none"` | No tool is called |
| `"required"` | The model must call one |
| a tool's name | The model must call that one |

A model that takes no forced choice (Claude Opus and Sonnet from 5.5 on, Fable and Mythos from 5.1
on, Meta's) raises `RequestError` before
anything is sent; `model_catalog.get(model).tool_choice_modes` lists what a model takes
([Model Catalog](model-catalog.md); there, `named` means a tool's name).

`logprobs=True` asks for the log probability of each token of the answer, in the provider's own
form, in `response.logprobs`. OpenAI's GPT-4 and GPT-5 models give it, and so do its GPT-6 ones at
the effort `none` and OpenAI-compatible servers. Meta raises `RequestError`.
Elsewhere it is not sent, and `response.logprobs` is `None`.

---

## Extended thinking

Models can reason through a problem before answering:

```python
response = await llm.complete(
    "Solve this step by step: what is 127 * 389?",
    thinking=True,
    thinking_effort="high",
)

for block in response.thinking:
    print(f"[Thinking] {block.text}")

print(f"Answer: {response.text}")
```

Three options drive it: `thinking=True` asks for thinking (and, where the provider hides it, for
a summary to show in `Response.thinking`), `thinking_effort` sets how hard the model thinks, and
`thinking_budget` caps thinking tokens on the models that take a budget. Each adapter applies
them by the model's documented rules and raises `RequestError` before sending when the model
does not take a value; a model the adapter does not know gets the rules of the provider's
current generation (on OpenAI, looser ones: every effort).

| Provider and models | `thinking=True` | `thinking_effort` | `thinking_budget` |
|---|---|---|---|
| Anthropic: Claude 5 family, Mythos Preview, Opus 4.8, 4.7, 4.6, Sonnet 4.6 | adaptive thinking, summarized | `low` to `max` (no `xhigh` on Mythos Preview and the 4.6 models), applies alone | ignored, with a warning |
| Anthropic: Opus, Sonnet, Haiku 4.5 and the listed models before them | a budget of 10,000 tokens | a budget (2,048, 5,000 or 10,000), turns thinking on | at least 1,024; turns thinking on |
| OpenAI (`api.openai.com`) | sends `reasoning.effort` (`high` unless an effort is given) and asks for reasoning summaries (none at `none`); `RequestError` on a model that does not reason | checked per model, applies alone (`"none"` stops a model that reasons by default) | ignored, with a warning |
| OpenAI-compatible servers (`base_url=` on another host) | sends `reasoning_effort` (`high` unless an effort is given); the server's reasoning deltas become thinking | any effort the SDK names, applies alone | ignored, with a warning |
| Gemini 3 | thought summaries, and level `high` when no effort is given | the model's thinking levels, applies alone | ignored, with a warning |
| Gemini 2.5 | thought summaries, and a budget of 10,000 when no effort is given | a budget (2,048, 5,000 or 10,000) | within the model's documented range |
| xAI | nothing more (4 agents on the multi-agent Grok); `RequestError` on a model that does not reason | `reasoning_effort` where the model documents one, applies alone (on the multi-agent Grok it picks the agents: 4, or 16 from `high` on) | ignored, with a warning |
| Meta (Muse) | reasoning summaries | `minimal` to `xhigh`, and `max` from `muse-spark-1.3` on; applies alone | ignored, with a warning |

On OpenAI's own host, tool calls go at any effort. Without `thinking` or `thinking_effort` no
effort is sent and the model runs at its default: GPT-5.5, GPT-5.6, the pro models and the GPT-6
models reason at `medium` (GPT-5.5 pro at `high`) even then, while
GPT-5.1, 5.2, 5.3 Codex and 5.4 run at `"none"`. `thinking_effort` applies on its own: pass
`thinking_effort="none"` to stop a model that reasons by default from reasoning, where the model
takes `"none"`; the Astra models, GPT-6.1 Sol, GPT-6.2 Sol and the pro models take no `"none"`
and always reason. A model that reasons
gets no `temperature` other than 1 (the `LLM` always sends one, so it is dropped), and a GPT-6
model that reasons gets no sampling parameter or logprobs at all.

On the Anthropic models that take a budget, the budget is added to `max_tokens`, so the answer
keeps its room; elsewhere reasoning tokens count toward `max_tokens`, so keep that budget
generous. Anthropic's SDK refuses to send without streaming a request it expects to take over
10 minutes (a `max_tokens` above about 21 000, the budget included): `complete()` streams such a
request and returns the same `Response`, unless you set a `timeout=` of your own, which turns
the SDK's refusal off. OpenAI's and Meta's raw reasoning stays encrypted: append `response.to_message()` to
the conversation and the next request replays it to the same model family, so a tool loop keeps
its chain of thought (the Anthropic and Gemini adapters replay their providers' thinking
signatures the same way). See
[Model Compatibility](model-compatibility.md) for each provider's models and limits.

---

See also: [Tools](tools.md) · [Middleware](middleware.md) · [Pricing & Cost Tracking](pricing.md) · [Model Catalog](model-catalog.md) · [Flow Architecture](flow-architecture.md) for using an `LLM` inside agent flows.
