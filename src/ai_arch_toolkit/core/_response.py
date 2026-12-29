"""Response types — output is typed (safe)."""

from __future__ import annotations

import contextlib
import json
from collections.abc import AsyncIterator, Callable, Iterator
from dataclasses import dataclass, field
from typing import Any, Literal

from ai_arch_toolkit.core._stream_lifecycle import StreamLifecycle, close_async, close_sync


@dataclass(frozen=True, slots=True)
class ToolCall:
    """A single tool invocation returned by the model."""

    id: str
    name: str
    input: dict[str, Any]


class UnreadInput(dict[str, Any]):
    """The ``input`` of a call whose arguments could not be read: their text, under ``_raw``.

    They were no JSON object, or the answer was cut inside them. The executor runs no tool with
    it, whatever the tool's schema takes. The type says so, not the name: a ``_raw`` that the
    model sent in valid JSON is an argument like any other, in a plain ``dict``. A plain ``dict``
    made of this one, or its JSON, therefore loses the mark; :meth:`copy` keeps it.

    The text cannot be read by its keys, so nobody knows whether it holds a secret: it is left
    out of the printed form, and of a trace (:class:`Redactor`).
    """

    __slots__ = ()

    def copy(self) -> UnreadInput:
        return UnreadInput(self)

    def __repr__(self) -> str:
        return "<an input that could not be read>"


@dataclass(frozen=True, slots=True, kw_only=True)
class ToolCallDelta:
    """A piece of a tool call the model is still writing (a ``tool_call_delta`` stream event).

    ``index`` is the call's place among the answer's tool calls, the same as in
    ``Response.tool_calls`` and in the order of the stream's finished ``tool_call`` events, so the
    pieces of one call share it. ``id`` and ``name`` are the provider's, on every piece; ``id`` is
    empty when the provider gives none, and the finished call then carries one of its own.
    ``input_json`` is the next piece of the call's input as JSON text: a call's pieces, joined in
    order, are its whole input, and an empty join an empty input (the first piece may be empty,
    sent as soon as the name is known).
    """

    index: int
    id: str
    name: str
    input_json: str = ""


@dataclass(frozen=True, slots=True, kw_only=True)
class Usage:
    """Disjoint token usage counters.

    ``input_tokens`` contains non-cached input only. Cache reads and writes are recorded
    separately, so total input is the sum of all three input counters. ``output_tokens`` includes
    billable reasoning/thinking tokens where the provider reports them separately.
    ``cache_write_1h_tokens`` says how many of ``cache_write_tokens`` were written for an hour,
    which Anthropic bills at a dearer rate.

    An image model bills image tokens at their own rates: ``image_input_tokens`` and
    ``image_output_tokens`` hold them, apart from the text counters. ``image_count`` counts the
    images of a provider that bills per image instead.
    """

    input_tokens: int = 0
    output_tokens: int = 0
    cache_write_tokens: int = 0
    cache_write_1h_tokens: int = 0
    cache_read_tokens: int = 0
    image_input_tokens: int = 0
    image_output_tokens: int = 0
    image_count: int = 0

    def __add__(self, other: Usage) -> Usage:
        """The counters of both, added one by one."""
        if not isinstance(other, Usage):
            return NotImplemented
        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cache_write_tokens=self.cache_write_tokens + other.cache_write_tokens,
            cache_write_1h_tokens=self.cache_write_1h_tokens + other.cache_write_1h_tokens,
            cache_read_tokens=self.cache_read_tokens + other.cache_read_tokens,
            image_input_tokens=self.image_input_tokens + other.image_input_tokens,
            image_output_tokens=self.image_output_tokens + other.image_output_tokens,
            image_count=self.image_count + other.image_count,
        )


def _uncached_input_tokens(
    total_input: int | None, cache_read: int | None, cache_write: int | None = None
) -> int:
    """Return the part of a provider's inclusive input-token count that no cache rate bills."""
    return max((total_input or 0) - (cache_read or 0) - (cache_write or 0), 0)


@dataclass(frozen=True, slots=True, kw_only=True)
class Attempt:
    """Record of a single LLM call attempt (successful or failed)."""

    model: str
    status: Literal["ok", "failed"]
    error: str | None = None
    error_type: str | None = None
    status_code: int | None = None
    usage: Usage | None = None
    duration: float = 0.0
    timestamp: float = 0.0
    retry_number: int = 0


@dataclass(frozen=True, slots=True)
class ThinkingBlock:
    """A thinking/reasoning block from the model."""

    text: str


@dataclass(frozen=True, slots=True, kw_only=True)
class GeneratedImage:
    """An image the model generated.

    Attributes:
        data: The image file's bytes.
        media_type: Its MIME type (``"image/png"``, ``"image/jpeg"``, ``"image/webp"``).
        revised_prompt: The prompt the provider rewrote and drew from, when it reports one.
    """

    data: bytes
    media_type: str
    revised_prompt: str = ""

    def __repr__(self) -> str:
        return f"GeneratedImage({self.media_type}, {len(self.data)} bytes)"


@dataclass(frozen=True, slots=True)
class OutputSchema:
    """Structured output schema definition.

    Use directly or pass a Pydantic model class to ``_resolve_output_schema()``.
    """

    name: str
    schema: dict[str, Any]
    strict: bool = True
    model_class: type | None = None

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("OutputSchema.name must be a non-empty string")
        if not self.schema:
            raise ValueError("OutputSchema.schema must be a non-empty dict")


def _resolve_output_schema(schema: OutputSchema | type) -> OutputSchema:
    """Accept ``OutputSchema`` or a Pydantic model class, return ``OutputSchema``."""
    if isinstance(schema, OutputSchema):
        return schema
    try:
        from pydantic import BaseModel

        if isinstance(schema, type) and issubclass(schema, BaseModel):
            return OutputSchema(
                name=schema.__name__,
                schema=schema.model_json_schema(),
                model_class=schema,
            )
    except ImportError:
        pass
    raise TypeError(f"Expected OutputSchema or Pydantic model, got {type(schema)}")


@dataclass(frozen=True, slots=True, kw_only=True)
class Citation:
    """A citation from a web search or grounding result."""

    text: str
    url: str = ""
    title: str = ""
    start_index: int | None = None
    end_index: int | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class Response:
    """Immutable LLM response with string-like convenience.

    ``cost`` is what the provider said the call cost, or else its tokens at the bundled price
    table; ``None`` is an unknown cost. It leaves out what a hosted web search or code execution
    charges apart (the run's meter says that the cost is unknown), and does not follow the
    ``pricer`` of a run.
    """

    text: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    thinking: tuple[ThinkingBlock, ...] = ()
    images: tuple[GeneratedImage, ...] = ()
    parsed: Any = None  # populated only when output_schema was requested
    parse_error: str = ""  # why the answer does not fit the output_schema requested, if so
    usage: Usage = field(default_factory=Usage)
    cost: float | None = None
    provider_cost: float | None = None  # exact per-request USD reported by the provider
    stop_reason: str = ""
    model: str = ""
    raw: Any = None
    response_id: str = ""
    logprobs: Any = None
    citations: tuple[Citation, ...] = ()
    attempts: tuple[Attempt, ...] = ()

    # --- shortcut properties ---

    @property
    def tokens(self) -> int:
        """Non-cached input plus output tokens, image tokens included; cache counters remain
        separate."""
        usage = self.usage
        return (
            usage.input_tokens
            + usage.output_tokens
            + usage.image_input_tokens
            + usage.image_output_tokens
        )

    @property
    def input_tokens(self) -> int:
        return self.usage.input_tokens

    @property
    def output_tokens(self) -> int:
        return self.usage.output_tokens

    @property
    def has_tool_calls(self) -> bool:
        return len(self.tool_calls) > 0

    def to_message(self) -> dict[str, Any]:
        """Convert this response to a provider-agnostic assistant message dict.

        Returns a dict suitable for appending to a conversation history and
        passing back to ``LLM.complete()`` or provider ``complete()``.

        If ``raw`` contains a provider SDK response with additional metadata
        (e.g. Gemini thought signatures), it is preserved under ``_raw`` so
        provider-specific message formatters can use the original parts.
        """
        msg: dict[str, Any] = {"role": "assistant", "content": self.text}
        if self.tool_calls:
            msg["tool_calls"] = [
                {"id": tc.id, "name": tc.name, "input": tc.input.copy()} for tc in self.tool_calls
            ]
        if self.parsed is not None:
            msg["parsed"] = self.parsed
        if self.raw is not None:
            msg["_raw"] = self.raw
        return msg

    # --- string-like behaviour ---

    def __str__(self) -> str:
        return self.text

    def __repr__(self) -> str:
        parts = [f"text={self.text!r}"]
        if self.tool_calls:
            parts.append(f"tool_calls=[{', '.join(tc.name for tc in self.tool_calls)}]")
        if self.images:
            parts.append(f"images={len(self.images)}")
        return f"Response({', '.join(parts)})"

    def __bool__(self) -> bool:
        return bool(self.text) or bool(self.tool_calls) or bool(self.images)


# ---------------------------------------------------------------------------
# Stream wrappers
# ---------------------------------------------------------------------------


class StreamResponse:
    """Async-iterable stream that accumulates a final ``Response``.

    Usage::

        stream = llm.stream("Hello")
        async for chunk in stream:
            print(chunk, end="")
        print(stream.response.cost)
    """

    __slots__ = ("_aiter", "_chunks", "_finalizer", "_lifecycle", "_response")

    def __init__(
        self,
        aiter: AsyncIterator[str],
        finalizer: Callable[[str], Response],
        *,
        lifecycle: StreamLifecycle | None = None,
    ) -> None:
        self._aiter = aiter
        self._finalizer = finalizer
        self._lifecycle = lifecycle
        self._response: Response | None = None
        self._chunks: list[str] = []

    def __aiter__(self) -> StreamResponse:
        return self

    async def __anext__(self) -> str:
        try:
            chunk = await self._aiter.__anext__()
            self._chunks.append(chunk)
            return chunk
        except StopAsyncIteration:
            self._response = self._finalizer("".join(self._chunks))
            raise

    def _abandon(self) -> None:
        if self._lifecycle is not None:
            self._lifecycle.abandon()

    @property
    def response(self) -> Response | None:
        """Available after stream is fully consumed. ``None`` during iteration."""
        return self._response

    @property
    def partial_parsed(self) -> Any:
        """The JSON value the text so far begins with, once it is whole, or ``None``.

        Read from the text each time it is asked for, so a stream nobody asks costs nothing.
        """
        with contextlib.suppress(ValueError):
            return json.JSONDecoder().raw_decode("".join(self._chunks).lstrip())[0]
        return None

    async def __aenter__(self) -> StreamResponse:
        return self

    async def _close_iterator(self) -> None:
        """Close the lazy provider pipeline without changing response semantics."""
        await close_async(self._aiter)

    async def aclose(self) -> None:
        """Abandon the stream, close provider resources, and retain its partial response."""
        if self._response is not None:
            return
        self._abandon()
        await self._close_iterator()
        self._response = self._finalizer("".join(self._chunks))

    async def __aexit__(self, *args: Any) -> None:
        # Unwinding on an exception means the stream was interrupted mid-way — do NOT finalize it
        # as a clean success (the metered finalizer would settle it, under-recording spend and
        # mislabelling a failed call). Still close the provider pipeline immediately.
        if args and args[0] is not None:
            self._abandon()
            await self._close_iterator()
            return
        await self.aclose()


class SyncStreamResponse:
    """Sync-iterable stream that accumulates a final ``Response``.

    Usage::

        stream = llm.stream_sync("Hello")
        for chunk in stream:
            print(chunk, end="")
        print(stream.response.cost)
    """

    __slots__ = ("_chunks", "_finalizer", "_iter", "_lifecycle", "_response")

    def __init__(
        self,
        sync_iter: Iterator[str],
        finalizer: Callable[[str], Response],
        *,
        lifecycle: StreamLifecycle | None = None,
    ) -> None:
        self._iter = sync_iter
        self._finalizer = finalizer
        self._lifecycle = lifecycle
        self._response: Response | None = None
        self._chunks: list[str] = []

    def _abandon(self) -> None:
        if self._lifecycle is not None:
            self._lifecycle.abandon()

    @property
    def response(self) -> Response | None:
        """Available after stream is fully consumed. ``None`` during iteration."""
        return self._response

    def __iter__(self) -> Iterator[str]:
        for chunk in self._iter:
            self._chunks.append(chunk)
            yield chunk
        self._response = self._finalizer("".join(self._chunks))

    def __enter__(self) -> SyncStreamResponse:
        return self

    def _close_iterator(self) -> None:
        close_sync(self._iter)

    def close(self) -> None:
        """Abandon the stream and retain the response accumulated so far."""
        if self._response is not None:
            return
        self._abandon()
        self._close_iterator()
        self._response = self._finalizer("".join(self._chunks))

    def __exit__(self, *args: Any) -> None:
        # See StreamResponse.__aexit__: don't settle an exception-interrupted stream as a success.
        if args and args[0] is not None:
            self._abandon()
            self._close_iterator()
            return
        self.close()


# ---------------------------------------------------------------------------
# Rich streaming event wrappers
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class StreamEvent:
    """Structured streaming event (text chunk, thinking block, tool call, a piece of one, or
    image).

    ``partial`` marks an incremental fragment rather than a finished unit.
    Providers that stream reasoning token-by-token (OpenAI-compatible servers)
    set ``partial=True`` on each ``thinking`` event; concatenate consecutive
    partial thinking events for the full trace. Providers that emit complete
    thinking blocks (Anthropic) leave it ``False``. The finalized
    ``Response.thinking`` always holds complete blocks regardless.

    An ``image`` event carries a generated image: ``partial=True`` for a preview the provider
    sends while it draws (OpenAI's partial images, Gemini's interim thought images), ``False``
    for a finished one. The finalized ``Response.images`` holds the finished images only.

    A ``tool_call_delta`` event (always ``partial``) carries a :class:`ToolCallDelta`: a piece of
    a call while the model writes it, where the provider streams calls (Anthropic, the Responses
    API, Chat Completions), or the whole call as soon as it arrives (Gemini, xAI). Each call still
    ends in one ``tool_call`` event, after the stream, with its parsed input.
    """

    kind: Literal["text", "thinking", "tool_call", "tool_call_delta", "image"]
    text: str = ""
    thinking: ThinkingBlock | None = None
    tool_call: ToolCall | None = None
    partial: bool = False
    image: GeneratedImage | None = None
    tool_call_delta: ToolCallDelta | None = None


class RichStreamResponse:
    """Async-iterable stream of ``StreamEvent`` with finalized ``Response``.

    Usage::

        stream = llm.stream_events("Hello")
        async for event in stream:
            if event.kind == "text":
                print(event.text, end="")
        print(stream.response.cost)
    """

    __slots__ = ("_aiter", "_finalizer", "_lifecycle", "_response", "_text_chunks")

    def __init__(
        self,
        aiter: AsyncIterator[StreamEvent],
        finalizer: Callable[[str], Response],
        *,
        lifecycle: StreamLifecycle | None = None,
    ) -> None:
        self._aiter = aiter
        self._finalizer = finalizer
        self._lifecycle = lifecycle
        self._response: Response | None = None
        self._text_chunks: list[str] = []

    def __aiter__(self) -> RichStreamResponse:
        return self

    async def __anext__(self) -> StreamEvent:
        try:
            event = await self._aiter.__anext__()
            if event.kind == "text":
                self._text_chunks.append(event.text)
            return event
        except StopAsyncIteration:
            self._response = self._finalizer("".join(self._text_chunks))
            raise

    def _abandon(self) -> None:
        if self._lifecycle is not None:
            self._lifecycle.abandon()

    @property
    def response(self) -> Response | None:
        """Available after stream is fully consumed. ``None`` during iteration."""
        return self._response

    async def __aenter__(self) -> RichStreamResponse:
        return self

    async def _close_iterator(self) -> None:
        """Close the lazy provider pipeline without changing response semantics."""
        await close_async(self._aiter)

    async def aclose(self) -> None:
        """Abandon the stream, close provider resources, and retain its partial response."""
        if self._response is not None:
            return
        self._abandon()
        await self._close_iterator()
        self._response = self._finalizer("".join(self._text_chunks))

    async def __aexit__(self, *args: Any) -> None:
        # See StreamResponse.__aexit__: an exception-interrupted stream must NOT be settled as a
        # clean success. Still close the provider pipeline immediately.
        if args and args[0] is not None:
            self._abandon()
            await self._close_iterator()
            return
        await self.aclose()


class SyncRichStreamResponse:
    """Sync-iterable stream of ``StreamEvent`` with finalized ``Response``."""

    __slots__ = ("_finalizer", "_iter", "_lifecycle", "_response", "_text_chunks")

    def __init__(
        self,
        sync_iter: Iterator[StreamEvent],
        finalizer: Callable[[str], Response],
        *,
        lifecycle: StreamLifecycle | None = None,
    ) -> None:
        self._iter = sync_iter
        self._finalizer = finalizer
        self._lifecycle = lifecycle
        self._response: Response | None = None
        self._text_chunks: list[str] = []

    def _abandon(self) -> None:
        if self._lifecycle is not None:
            self._lifecycle.abandon()

    @property
    def response(self) -> Response | None:
        """Available after stream is fully consumed. ``None`` during iteration."""
        return self._response

    def __iter__(self) -> Iterator[StreamEvent]:
        for event in self._iter:
            if event.kind == "text":
                self._text_chunks.append(event.text)
            yield event
        self._response = self._finalizer("".join(self._text_chunks))

    def __enter__(self) -> SyncRichStreamResponse:
        return self

    def _close_iterator(self) -> None:
        close_sync(self._iter)

    def close(self) -> None:
        """Abandon the stream and retain the response accumulated so far."""
        if self._response is not None:
            return
        self._abandon()
        self._close_iterator()
        self._response = self._finalizer("".join(self._text_chunks))

    def __exit__(self, *args: Any) -> None:
        # See StreamResponse.__aexit__: don't settle an exception-interrupted stream as a success.
        if args and args[0] is not None:
            self._abandon()
            self._close_iterator()
            return
        self.close()
