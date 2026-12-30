# Moderation

Content moderation that plugs into the LLM middleware chain to screen **input** (before the call) and/or **output** (after the response). Two moderator backends ship in the box, both built on a common `Moderator` protocol.

## Moderators

### OpenAIModerator

Uses OpenAI's free `omni-moderation-latest` endpoint. Returns a flagged verdict, the triggered category names, and the non-zero per-category scores.

```python
from ai_arch_toolkit.toolkit.moderation import OpenAIModerator

mod = OpenAIModerator()                       # api_key from env; model overridable
result = await mod.moderate("some text")
result.flagged      # bool
result.categories   # list[str]
result.scores       # dict[str, float]
```

`OpenAIModerator(*, api_key=None, model="omni-moderation-latest")` needs the `openai` extra. It's an async context manager (`async with OpenAIModerator() as mod: ...`) and exposes `moderate()` / `moderate_sync()`.

When the service cannot be reached there is no verdict, and `moderate()` raises a `ProviderError`.
Under `ModerationMiddleware` the call fails with it, even with `on_flagged="warn"`, which is about
flagged texts. When it is the output check that fails, the answer is already paid. To let texts through
unchecked in that case, use `LLMModerator` with `fail_behavior="open"`.

### LLMModerator

Uses any `LLM` as a classifier against your own category list — handy for custom policies or providers without a moderation endpoint.

```python
from ai_arch_toolkit import LLM
from ai_arch_toolkit.toolkit.moderation import LLMModerator

classifier = LLM("claude-haiku-4-5")
mod = LLMModerator(classifier, ["Violence", "Harassment", "PII"], fail_behavior="closed")
result = await mod.moderate("some text")
```

`LLMModerator(llm, categories, *, fail_behavior="closed")`. With `fail_behavior="closed"` (default) a classification failure flags the content (fail safe); `"open"` lets it through. The classifier's JSON is read inside a code fence too, and with its booleans as text (`"false"`). A budget denial (`AdmissionDenied`) is raised, not treated as a failure. Don't attach `ModerationMiddleware` to the classifier `LLM` itself — that would recurse.

Both return a **`ModerationResult`**: `flagged`, `categories`, `scores`, `explanation`, `raw`.

---

## ModerationMiddleware

Wires a moderator into an `LLM` so checks run automatically.

```python
from ai_arch_toolkit import LLM
from ai_arch_toolkit.toolkit.moderation import ModerationMiddleware, OpenAIModerator

mw = ModerationMiddleware(
    input=OpenAIModerator(),     # screen the user prompt before the call
    output=None,                 # optionally screen the model's reply too
    on_flagged="raise",          # "raise" -> ModerationError, "warn" -> log only
)
llm = LLM("claude-sonnet-5", middleware=[mw])

response = llm.complete_sync("User prompt here")  # raises ModerationError if flagged
```

`ModerationMiddleware(*, input=None, output=None, on_flagged="raise", tool_results=False)` — supply at least one of `input` / `output`. When flagged, `"raise"` throws `ModerationError` (carrying `categories` and `explanation`); `"warn"` only logs.

Input moderation screens the text of the latest `user` message, in any form: a string, dict parts with a `text` key, core `Content` parts (plain strings, `cache()`) and text documents. An image or a PDF has no text to screen. In a tool loop the same question goes to the model once per round, and is screened once.

`tool_results=True` also screens what the tools return, before the model reads it. It is off by default: each round of results is one more call to the moderator, and the pages a tool fetches often mention what they do not promote.

Output moderation screens `response.text`.

> Input moderation runs before the provider is called, for `complete()` and streams alike. Output moderation on a stream runs once it has been fully consumed — the text has already reached the consumer by then — so screen input, or buffer the stream yourself, when output must be blocked before display.

---

See also: [Middleware](middleware.md) for the hook model and execution order.
