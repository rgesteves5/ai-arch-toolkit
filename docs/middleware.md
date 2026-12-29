# Middleware

Middleware hooks into every LLM call — before the request and after the response. Use it for cost tracking, logging, context injection, moderation, or memory.

```python
from ai_arch_toolkit import LLM, Middleware, Request, Response

class CostTracker:
    """Track cumulative cost across all LLM calls."""

    def __init__(self):
        self.total_cost = 0.0

    def before(self, request: Request) -> Request:
        # Modify the request (add context, filter messages, etc.)
        return request

    def after(self, request: Request, response: Response) -> Response:
        self.total_cost += response.cost or 0.0  # an unknown cost (None) is left out of the total
        print(f"Call cost: ${response.cost or 0.0:.4f} | Total: ${self.total_cost:.4f}")
        return response

tracker = CostTracker()
llm = LLM("claude-sonnet-5", middleware=[tracker])
```

---

## Request object

```python
request.messages    # list of message dicts
request.system      # system prompt (str | None)
request.tools       # tool definitions (list | None)
request.model       # model name
request.kwargs      # extra provider kwargs
request.state       # a dict the hooks of this call share; never sent
```

Change a request with `dataclasses.replace(request, system=...)`, which keeps the fields you do not
name. Keep what `after` needs from `before` (a start time, a span) in `request.state`, not on the
middleware: concurrent calls share the middleware, not the request.

A middleware defines both hooks (or their async variants, below): `before` returns a (possibly new) `Request`; `after` returns a (possibly new) `Response`. A hook with nothing to do returns its argument.

The hooks also run for `generate_image()`. An image model takes no system prompt and no tools, so a
middleware that adds either makes that call fail with `RequestError`: give the `LLM` that draws its
own list of middleware.

---

## Async middleware

If your middleware needs async work (database lookups, API calls), implement `abefore` / `aafter`:

```python
class AsyncMiddleware:
    async def abefore(self, request: Request) -> Request:
        context = await fetch_from_database(request.messages[-1])
        # ... modify request ...
        return request

    async def aafter(self, request: Request, response: Response) -> Response:
        await log_to_database(response)
        return response
```

The framework auto-detects async variants and falls back to the sync hooks if they're absent.

A middleware may also define `on_error(request, error)`, plain or async: it runs when the call fails
or is cancelled after this middleware's `before`, in place of `after`. One whose own `before` or
`after` raises is not told: it cleans up itself. Use it to release or close
what `before` opened. The error is raised all the same. Keep an async one short: a call that is
cancelled, or stopped by the time limit of its step or its flow, ends only after it. A second
cancellation cuts it short, and the other middleware are still told.

The same hooks run for every call — `complete()`, `stream()`, `stream_events()`, and their sync wrappers:

- **`complete()`** runs `abefore`, the provider call (with its retries and fallbacks), then `aafter`.
- **Streams** run `abefore` when iteration starts, before the provider is called, so a middleware that raises (e.g. input moderation) stops the stream before any provider I/O. Budget admission and pricing then use the request as `abefore` left it. `aafter` runs once the stream has been fully consumed, on the final `Response`, before the stream reports completion. An abandoned stream skips it, and closing a sync stream while `aafter` runs cancels the hook.
- **The inputs of a tool call**, when an `after` changes them, are best changed in `call.input.copy()`. A new `dict` made of an input that could not be read loses its mark, and a tool that takes any argument name would then run with the broken text (see [Argument validation](safety.md#argument-validation)).
- **Fallbacks** receive the request after the primary LLM's middleware (messages, system, tools, and the kwargs the hooks changed; each fallback keeps its own defaults), and the primary's `aafter` runs once on whichever response finished.

---

## Execution order

`before` hooks run **in order** (first middleware first). `after` hooks run **in reverse** (last middleware first). This creates an onion-like wrapping:

```
Request  → MW1.before → MW2.before → MW3.before → Provider
Response ← MW1.after  ← MW2.after  ← MW3.after  ← Provider
```

The order decides what memory and moderation see of each other:

| `middleware=` | A flagged question | A flagged answer |
|---|---|---|
| `[memory, moderation]` | is searched in memory (and embedded), then refused | is not recorded |
| `[moderation, memory]` | is refused before the search | is recorded, then refused |

**Example** — a logger wrapping a cost guard:

```python
class Logger:
    def before(self, req: Request) -> Request:
        print(f"[log] Sending {len(req.messages)} messages")
        return req
    def after(self, req: Request, res: Response) -> Response:
        print(f"[log] Got {res.usage.output_tokens} tokens")
        return res

class CostGuard:
    def __init__(self, budget: float):
        self.spent = 0.0
        self.budget = budget
    def before(self, req: Request) -> Request:
        return req
    def after(self, req: Request, res: Response) -> Response:
        self.spent += res.cost or 0.0
        if self.spent > self.budget:
            raise RuntimeError(f"Budget exceeded: ${self.spent:.2f}")
        return res

llm = LLM("claude-sonnet-5", middleware=[Logger(), CostGuard(1.00)])
# Request:  Logger.before → CostGuard.before (no-op) → Provider
# Response: CostGuard.after → Logger.after ← Provider
```

---

## Built-in middleware

Several ready-made middlewares ship in the box — drop them into `middleware=[...]`.

### RateLimitMiddleware

Proactive client-side rate limiting via a token bucket. Smooths bursts so you stay under a provider's requests-per-minute ceiling.

```python
from ai_arch_toolkit import LLM, RateLimitMiddleware

llm = LLM("claude-sonnet-5", middleware=[RateLimitMiddleware(requests_per_minute=60)])
# burst defaults to int(requests_per_minute); override with burst=...
```

> The limiter acts in `abefore`, which runs for `complete()` and for every stream (before the provider is called), so streamed calls are rate limited too. One limiter holds its rate across threads and event loops.
>
> It counts calls, not requests: a call that is retried twice sends three requests and takes one permit. Near a provider's ceiling, set a lower rate, or fewer retries.

### TracingMiddleware

Emits an OpenTelemetry span per LLM call, tagged with input/output tokens, cost (left out when it is unknown), and duration; a failed call's span records its error. It's a **no-op if OpenTelemetry isn't installed**, so it's safe to leave in.

```python
from ai_arch_toolkit import LLM, TracingMiddleware

llm = LLM("claude-sonnet-5", middleware=[TracingMiddleware(tracer_name="my-app")])
```

### MemoryMiddleware & ModerationMiddleware

- **`MemoryMiddleware`** — auto-injects relevant memories into the system prompt and records each answer. See [Memory](memory.md#memorymiddleware).
- **`ModerationMiddleware`** — screens input and/or output through a content moderator. See [Moderation](moderation.md).

---

See also: [LLM Facade](llm.md) · [Pricing & Cost Tracking](pricing.md) for run-wide budgets via `BudgetPolicy`.
