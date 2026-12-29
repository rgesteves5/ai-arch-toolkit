"""The provider contract: pure preparation, I/O behind one error mapper, one assembly."""

from __future__ import annotations

import asyncio
import contextlib
import copy
import dataclasses
import json
import logging
import math
import re
import threading
import time
import uuid
import warnings
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Callable, Hashable, Iterable, Iterator, Mapping
from contextvars import ContextVar
from dataclasses import dataclass, field, fields
from email.utils import parsedate_to_datetime
from typing import Any, ClassVar, Literal, cast

from ai_arch_toolkit.core._content import DocumentPart, ImagePart
from ai_arch_toolkit.core._exceptions import (
    Delivery,
    ProviderError,
    ProviderTimeout,
    RequestError,
    ResponseError,
    TransportError,
)
from ai_arch_toolkit.core._images import ImageRequest
from ai_arch_toolkit.core._middleware import Request
from ai_arch_toolkit.core._parts import content_parts, part_text
from ai_arch_toolkit.core._pricing import _estimate_response_cost
from ai_arch_toolkit.core._response import (
    OutputSchema,
    Response,
    StreamEvent,
    ToolCall,
    ToolCallDelta,
    UnreadInput,
    Usage,
)
from ai_arch_toolkit.core._stream_lifecycle import close_async

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Shared constants — used by providers that map effort → token budget
# ---------------------------------------------------------------------------

# Default budget when thinking_effort maps to token budget (Anthropic, Gemini 2.5)
THINKING_EFFORT_BUDGETS: dict[str, int] = {
    "low": 2048,
    "medium": 5000,
    "high": 10000,
}
DEFAULT_THINKING_BUDGET: int = 10000


def transport_error(
    exc: BaseException,
    *,
    not_sent: tuple[type[BaseException], ...],
    timeouts: tuple[type[BaseException], ...],
) -> TransportError | ProviderTimeout:
    """A transport failure, from the HTTP library's exception (an SDK error's ``__cause__``).

    A failure while connecting or waiting for a pooled connection (``not_sent``) never sent the
    request; any other may have been received and billed.
    """
    delivery: Delivery = "not_sent" if isinstance(exc, not_sent) else "indeterminate"
    if isinstance(exc, timeouts):
        return ProviderTimeout(str(exc) or type(exc).__name__, delivery=delivery)
    return TransportError(str(exc) or type(exc).__name__, delivery=delivery)


def refused_or_unread(exc: Exception, *, sent: bool) -> RequestError | ResponseError:
    """An exception the SDK raised outside its own error types.

    Before the request was handed to the transport, the SDK refused it (its own validation or
    serialization): nothing was sent. After, the response could not be read: it may be billed.
    """
    if sent:
        return ResponseError(f"the provider's response could not be read: {exc!r}")
    return RequestError(f"the SDK refused the request before sending it: {exc!r}")


@dataclass(slots=True)
class Dispatch:
    """Whether one call's request has been handed to the transport, and how many HTTP requests
    were: more than one for an answer the SDK fetches in parts."""

    sent: bool = False
    requests: int = 0


_dispatch: ContextVar[Dispatch | None] = ContextVar("provider_dispatch", default=None)


def mark_dispatched() -> None:
    """Record that the current call's request left the SDK for the transport."""
    current = _dispatch.get()
    if current is not None:
        current.sent = True


def dispatched() -> bool:
    """Whether the current call's request has left the SDK for the transport."""
    current = _dispatch.get()
    return current is not None and current.sent


async def on_request(request: object) -> None:
    """An ``httpx``/``httpx2`` request event hook: the SDK hands a built request to the
    transport. Adapters install it on their SDK's HTTP client."""
    mark_dispatched()
    current = _dispatch.get()
    if current is not None:
        current.requests += 1


def _parse_retry_after(value: str | None) -> float | None:
    """Parse a retry-after header value to seconds.

    A number of seconds, or an HTTP date (RFC 9110, section 10.2.3). Returns None if missing or
    unparseable.
    """
    if value is None:
        return None
    try:
        seconds = float(value)
    except (ValueError, TypeError):
        try:
            seconds = parsedate_to_datetime(value).timestamp() - time.time()
        except (ValueError, TypeError):
            logger.debug("Could not parse retry-after header: %r", value)
            return None
    return max(0.0, seconds) if math.isfinite(seconds) else None


# One lock for every provider, held while a client is built: one of its own would keep an ``LLM``
# that has not been used from being copied.
_CLIENTS = threading.Lock()


class LoopAwareClientCache:
    """Build an async SDK client on first use, one for each live event loop.

    Building a provider does no work bound to an event loop (G-17): an app may build its ``LLM``
    in a worker thread or before its loop runs, and a gRPC aio channel (xAI's) cannot be created
    outside a running loop. Providers install a factory with ``_install_client``; the ``_client``
    property builds the client when it is first read, which in a call is inside the loop.

    An async SDK client binds its connection pool (httpx2, gRPC aio) to the loop that served its
    first request, and fails on any other. The sync wrappers drive every call through a fresh
    ``asyncio.run()`` loop, closed afterwards, and inside a running loop (Jupyter, FastAPI) that
    second loop runs beside the first: each loop gets its own client, and a closed loop's is
    dropped. A client assigned directly (``provider._client = mock`` in tests) has no factory and
    serves every loop.
    """

    _client_value: Any = None  # assigned directly, or built before any loop ran
    _client_factory: Callable[[], Any] | None = None
    _loop_clients: dict[asyncio.AbstractEventLoop, Any]

    def _install_client(self, factory: Callable[[], Any]) -> None:
        """Install the factory of the SDK client, which ``_client`` builds on first use."""
        self._client_value = None
        self._client_factory = factory
        self._loop_clients = {}

    @property
    def _client(self) -> Any:
        factory = self._client_factory
        if factory is None:
            return self._client_value
        try:
            loop: asyncio.AbstractEventLoop | None = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        with _CLIENTS:
            if loop is None:
                if self._client_value is None:
                    self._client_value = factory()
                return self._client_value
            self._drop_closed_loops()
            if loop not in self._loop_clients:
                # A client built before any loop ran belongs to the first that uses it.
                early, self._client_value = self._client_value, None
                self._loop_clients[loop] = factory() if early is None else early
            return self._loop_clients[loop]

    @_client.setter
    def _client(self, value: Any) -> None:
        self._client_value = value
        self._client_factory = None

    def _drop_closed_loops(self) -> None:
        """Forget the clients of closed loops: their connections died with the loop, and closing
        them from another would touch the dead one."""
        for loop in [loop for loop in self._loop_clients if loop.is_closed()]:
            del self._loop_clients[loop]

    async def close(self) -> None:
        """Close the SDK clients that were built: a provider that never ran built none.

        The client of a loop running in another thread is closed there, without waiting for it. A
        later call builds a new client.
        """
        if self._client_factory is None:
            if self._client_value is not None:
                await self._close_client(self._client_value)
            return
        with _CLIENTS:
            self._drop_closed_loops()
            clients, self._loop_clients = self._loop_clients, {}
            early, self._client_value = self._client_value, None
        here = asyncio.get_running_loop()
        own = [early] if early is not None else []
        for loop, client in clients.items():
            if loop is here or not loop.is_running():  # an idle loop may never run again
                own.append(client)
                continue
            closing = self._close_client(client)
            try:
                asyncio.run_coroutine_threadsafe(closing, loop)
            except RuntimeError:  # it closed meanwhile
                closing.close()
        for client in own:
            await self._close_client(client)

    async def _close_client(self, client: Any) -> None:
        """Close ``client``; an SDK whose client closes another way overrides this."""
        await client.close()


# ---------------------------------------------------------------------------
# What an adapter does with a model (D63): the model catalog's kind="adapter" facts
# ---------------------------------------------------------------------------

type ThinkingMode = Literal["none", "optional", "always"]
type ToolChoiceMode = Literal["auto", "none", "required", "named"]
type InputModality = Literal["text", "image", "pdf", "audio", "video"]
type OutputModality = Literal["text", "image"]

# The reasoning efforts, weakest first: the order a model's efforts are listed in.
EFFORT_ORDER = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
EVERY_TOOL_CHOICE: frozenset[ToolChoiceMode] = frozenset({"auto", "none", "required", "named"})
# The inputs the toolkit's content parts carry: text, ``ImagePart`` and ``DocumentPart`` (a PDF).
# No part carries audio or video.
CONTENT_PARTS: frozenset[InputModality] = frozenset({"text", "image", "pdf"})
# The ``ServerTool.type`` values ``core/_server_tools.py`` builds: the catalog's words for
# ``server_tools`` (a test keeps them equal; C05 adds its types to both).
SERVER_TOOL_TYPES = ("web_search", "code_execution", "image_generation")


def ordered_efforts(efforts: Iterable[str]) -> tuple[str, ...]:
    """``efforts`` weakest first, by :data:`EFFORT_ORDER`, each once."""
    return tuple(sorted(set(efforts), key=EFFORT_ORDER.index))


@dataclass(frozen=True, slots=True, kw_only=True)
class AdapterFacts:
    """What an adapter does with one model, read from its own tables: ``None`` where they say
    nothing. The model catalog takes them as ``kind="adapter"`` facts; an adapter never reads
    the catalog (D63).

    Attributes:
        tools: It sends function tools to the model.
        tool_choice_modes: The ``tool_choice`` forms it takes (``"named"``: a tool's name).
        structured_output: It sends ``output_schema``.
        json_mode: It takes ``json_mode`` (natively, or as an instruction).
        streaming: It streams the model's answers.
        thinking_mode: ``"none"``: the model does not reason, and ``thinking`` is refused;
            ``"optional"``: it reasons when asked; ``"always"``: it reasons unasked (an effort
            may lower it, and ``"none"`` among its efforts stops it).
        thinking_efforts: The ``thinking_effort`` values it takes, weakest first.
        thinking_budget: It takes a ``thinking_budget`` in tokens.
        server_tools: The server tools it sends, by ``ServerTool.type``.
        input_modalities: The inputs it sends to the model; the catalog narrows a published
            list to them.
        output_modalities: What its answers carry back; the catalog narrows a published list
            to them.
    """

    tools: bool | None = None
    tool_choice_modes: frozenset[ToolChoiceMode] | None = None
    structured_output: bool | None = None
    json_mode: bool | None = None
    streaming: bool | None = None
    thinking_mode: ThinkingMode | None = None
    thinking_efforts: tuple[str, ...] | None = None
    thinking_budget: bool | None = None
    server_tools: frozenset[str] | None = None
    input_modalities: frozenset[InputModality] | None = None
    output_modalities: frozenset[OutputModality] | None = None


# An image model no completion reaches: it only draws, from a prompt and input images (an image
# generation takes text and image parts only, ``image_prompt``), and the answer is the images.
DRAWS_ONLY = AdapterFacts(
    tools=False,
    tool_choice_modes=frozenset(),
    structured_output=False,
    json_mode=False,
    streaming=False,
    thinking_mode="none",
    thinking_efforts=(),
    thinking_budget=False,
    server_tools=frozenset(),
    input_modalities=frozenset({"text", "image"}),
    output_modalities=frozenset({"image"}),
)
# An image model that also completes, but takes no tools: a completion carries every content
# part (a PDF too), and its answer text and images.
DRAWS_WITHOUT_TOOLS = AdapterFacts(
    tools=False,
    tool_choice_modes=frozenset(),
    server_tools=frozenset(),
    input_modalities=CONTENT_PARTS,
    output_modalities=frozenset({"text", "image"}),
)


@dataclass(frozen=True, slots=True)
class Prepared[R]:
    """A request ready to send: the SDK's arguments, and what assembling its answer needs."""

    params: R
    output_schema: OutputSchema | None = None


@dataclass(frozen=True, slots=True)
class Done[F]:
    """The last item of an adapter's stream: the SDK's final object."""

    final: F


@dataclass(frozen=True, slots=True)
class Answer:
    """One attempt's assembled response, and whether the provider reported its usage."""

    response: Response
    usage_reported: bool


class BaseProvider[P, F](ABC):
    """A provider adapter in three phases (costura B).

    An adapter supplies seven small pieces: :meth:`prepare` builds the SDK request — synchronous
    and pure, raising ``RequestError`` for what the model or the adapter cannot take (an image
    generation is prepared by :meth:`prepare_image`, which only image-capable adapters override,
    and travels the same way) — and :meth:`output_token_bound` reads the output limit it carries;
    :meth:`send` and :meth:`open_stream` do all the I/O; :meth:`assemble` turns the SDK's final
    object into a ``Response`` and :meth:`usage` reads its usage; :meth:`map_error` is the one
    place that knows the SDK's exceptions. The algorithm lives here, once: :meth:`complete` and
    :meth:`stream` run the I/O inside the mapper and assemble the final object the same way, so a
    stream and a complete give the same ``Response`` by construction.
    """

    _model: str
    # Whether the SDK may fetch one answer with several requests, each billed: a failure after the
    # first is then never free, whatever its own status says.
    _answers_in_parts: ClassVar[bool] = False

    @classmethod
    def model_facts(cls, model: str) -> AdapterFacts:
        """What this adapter does with ``model``, read from its own tables: pure, with no client
        and no catalog (D63). An adapter with no rules per model says nothing."""
        return AdapterFacts()

    @abstractmethod
    def prepare(self, request: Request) -> P:
        """The SDK request for ``request``; synchronous, pure, and raising ``RequestError``."""

    def prepare_image(self, request: Request) -> P:
        """The SDK request for an image generation (``request.image`` is set).

        Pure like :meth:`prepare`. An adapter whose provider generates images overrides it, and
        its :meth:`send` and :meth:`assemble` take the result; this default refuses before any
        charge.
        """
        raise RequestError(
            f"{self._model}: {type(self).__name__} does not generate images; use an image model "
            "such as gpt-image-2.5-flare, gemini-3.1-flash-image or grok-imagine-image-2.0"
        )

    @abstractmethod
    def output_token_bound(self, prepared: P) -> int | None:
        """The most output tokens the answer to a prepared completion may bill: the limit the
        request carries, thinking included, as the provider will read it; ``None`` when it
        carries none. The meter holds it as the call's worst case (D49, D57)."""

    def image_token_bound(self, image: ImageRequest) -> int | None:
        """The most image output tokens one image of ``image`` costs, by the provider's published
        counts for the model, its quality and its size (G-40): ``0`` for a model billed per image,
        ``None`` where no count is published, and the meter holds its allowance."""
        return None

    def image_text_token_bound(self, image: ImageRequest) -> int | None:
        """The most text and thinking output tokens an image generation can bill, for a model
        that thinks or writes beside its images (G-40); ``None`` for one that bills none."""
        return None

    @abstractmethod
    async def send(self, prepared: P) -> F:
        """Send one request and return the SDK's response."""

    @abstractmethod
    def open_stream(self, prepared: P) -> AsyncIterator[StreamEvent | Done[F]]:
        """Stream one request: text and thinking as they arrive, then ``Done`` with the final."""

    @abstractmethod
    def assemble(self, final: F, prepared: P) -> Response:
        """The ``Response`` for the SDK's final object; its usage and cost are set by the base."""

    @abstractmethod
    def usage(self, final: F) -> Usage | None:
        """The final object's usage, or ``None`` when the provider reported none."""

    @abstractmethod
    def map_error(self, exc: Exception, *, sent: bool) -> ProviderError | None:
        """The normalized error for a failure; ``None`` to let it pass unchanged.

        ``sent`` says whether the request had been handed to the transport when ``exc`` was
        raised (see :func:`refused_or_unread`).
        """

    async def complete(self, prepared: P) -> Answer:
        """Send ``prepared`` and assemble the answer."""
        with self._mapped(Dispatch()):
            final = await self.send(prepared)
        return self._answer(final, prepared)

    async def stream(self, prepared: P) -> AsyncIterator[StreamEvent | Answer]:
        """Stream ``prepared``: its events, its tool calls, then the assembled answer."""
        dispatch = Dispatch()
        source = self.open_stream(prepared)
        done: Done[F] | None = None
        try:
            while True:
                with self._mapped(dispatch):
                    item = await anext(source, None)
                if item is None:
                    break
                if isinstance(item, Done):
                    done = item
                else:
                    yield item
        finally:
            await close_async(source)
        if done is None:
            raise ResponseError("the stream ended without a final message")
        answer = self._answer(done.final, prepared)
        for call in answer.response.tool_calls:
            yield StreamEvent(kind="tool_call", tool_call=call)
        yield answer

    @contextlib.contextmanager
    def _mapped(self, dispatch: Dispatch | None = None) -> Iterator[None]:
        """Run one I/O step: its failures leave through :meth:`map_error`."""
        dispatch = dispatch or Dispatch()
        token = _dispatch.set(dispatch)
        try:
            yield
        except ProviderError:
            raise
        except Exception as exc:
            error = self.map_error(exc, sent=dispatch.sent)
            if error is None:
                raise
            if self._answers_in_parts and dispatch.requests > 1:
                error.delivery = "indeterminate"  # the parts before this one were billed
            raise error from exc
        finally:
            _dispatch.reset(token)

    def _answer(self, final: F, prepared: P, *, batch: bool = False) -> Answer:
        """The ``Response`` for ``final``, with its usage and cost; ``batch`` prices a batch
        result at the batch rates."""
        try:
            response = self.assemble(final, prepared)
            usage = self.usage(final)
        except ProviderError:  # an answer that says it failed
            raise
        except Exception as exc:
            raise ResponseError(f"could not read the provider's response: {exc!r}") from exc
        cost = response.provider_cost
        if cost is None and usage is not None:
            cost = _estimate_response_cost(self._model, usage, is_batch=batch)
        response = dataclasses.replace(
            response,
            usage=usage or Usage(),
            cost=cost,
            tool_calls=named_calls(response.tool_calls),
            parse_error=_parse_error(response, getattr(prepared, "output_schema", None)),
        )
        return Answer(response, usage_reported=usage is not None)

    async def batch_submit(
        self,
        requests: list[dict[str, Any]],
        **kwargs: Any,
    ) -> str:
        """Submit a batch of requests. Returns a batch ID."""
        raise NotImplementedError(f"{type(self).__name__} does not support batch API")

    async def batch_status(self, batch_id: str) -> str:
        """Check batch status. Returns status string."""
        raise NotImplementedError(f"{type(self).__name__} does not support batch API")

    async def batch_results(self, batch_id: str) -> list[Any]:
        """Retrieve batch results."""
        raise NotImplementedError(f"{type(self).__name__} does not support batch API")

    async def count_tokens(
        self,
        messages: list[dict[str, Any]],
        *,
        system: str | None = None,
        tools: list[dict[str, Any]] | None = None,
    ) -> int:
        """Count tokens for the given messages. Override in providers that support it."""
        raise NotImplementedError(f"{type(self).__name__} does not support token counting")

    # ------------------------------------------------------------------
    # Lifecycle — concrete no-ops, providers override if needed
    # ------------------------------------------------------------------

    async def close(self) -> None:  # noqa: B027
        """Release resources. Override in providers that hold clients."""

    async def __aenter__(self) -> BaseProvider[P, F]:
        return self

    async def __aexit__(self, *args: Any) -> None:
        await self.close()


def named_calls(calls: tuple[ToolCall, ...]) -> tuple[ToolCall, ...]:
    """Each call with an id of its own, which its result names: a call that came without one, or
    with the id of an earlier call of the same answer (an OpenAI-compatible server may send
    either), gets a fresh one. Every answer gets it in ``_answer``; a Chat Completions batch line,
    read without an adapter, in ``chat_batch_response``."""
    taken: set[str] = set()
    named: list[ToolCall] = []
    for call in calls:
        fresh = not call.id or call.id in taken
        kept = dataclasses.replace(call, id=f"call_{uuid.uuid4().hex[:24]}") if fresh else call
        taken.add(kept.id)
        named.append(kept)
    return tuple(named)


class CallPieces:
    """The pieces of the tool calls one stream writes, as ``tool_call_delta`` events (G-37, D60).

    A call gets its place among the answer's calls when it starts, and every later piece of it
    carries that place, its id and its name. An adapter keys a call by what its provider's events
    name it with (a content block's index, an output index) and starts only the calls its
    :meth:`BaseProvider.assemble` makes into tool calls, in the same order.
    """

    __slots__ = ("_calls", "_written")

    def __init__(self) -> None:
        self._calls: dict[Hashable, ToolCallDelta] = {}  # each call's identity, no input
        self._written: dict[Hashable, str] = {}  # the input its pieces have written

    def __contains__(self, key: Hashable) -> bool:
        return key in self._calls

    def __len__(self) -> int:
        return len(self._calls)

    def start(
        self, key: Hashable, *, call_id: str, name: str, input_json: str = ""
    ) -> StreamEvent:
        """The first piece of a call: its place, id and name, with any input already written."""
        call = ToolCallDelta(index=len(self._calls), id=call_id, name=name)
        self._calls[key] = call
        self._written[key] = input_json
        return _piece_event(dataclasses.replace(call, input_json=input_json))

    def piece(self, key: Hashable, input_json: str) -> StreamEvent | None:
        """The next piece of a started call's input; none for an empty piece or an unknown key."""
        call = self._calls.get(key)
        if call is None or not input_json:
            return None
        self._written[key] += input_json
        return _piece_event(dataclasses.replace(call, input_json=input_json))

    def written(self, key: Hashable) -> str:
        """The input a call's pieces have written; empty for a call without one."""
        return self._written.get(key, "")

    def finish(self, key: Hashable, whole: str) -> StreamEvent | None:
        """What a call's pieces have not yet written of its whole input, which the provider sends
        at the end; none when they wrote it all (or ``whole`` is not what they began)."""
        written = self._written.get(key)
        if written is None or not whole.startswith(written):
            return None
        return self.piece(key, whole[len(written) :])


def _piece_event(piece: ToolCallDelta) -> StreamEvent:
    return StreamEvent(kind="tool_call_delta", tool_call_delta=piece, partial=True)


# ---------------------------------------------------------------------------
# Shared provider utilities
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True, kw_only=True)
class Options:
    """The toolkit's call options, read once from a request's keyword arguments."""

    thinking: bool = False
    thinking_effort: str | None = None
    thinking_budget: int | None = None
    output_schema: OutputSchema | None = None
    tool_choice: str | None = None
    json_mode: bool = False
    logprobs: bool = False
    structured_output_mode: str = "native"  # Anthropic's "prompt" fallback; ignored elsewhere
    params: dict[str, Any] = field(default_factory=dict)  # the SDK parameters forwarded as-is


_OPTION_NAMES = frozenset(option.name for option in fields(Options)) - {"params"}


def parse_options(kwargs: Mapping[str, Any], forwarded: frozenset[str], provider: str) -> Options:
    """Split a request's kwargs into the toolkit's options and the SDK parameters ``forwarded``.

    ``stop`` and ``stop_sequences`` are one parameter under two names: either reaches a provider
    that takes the other. Any other keyword is ignored with a warning that names ``provider``.
    """
    kwargs = _named_stop(kwargs, forwarded)
    unknown = set(kwargs) - forwarded - _OPTION_NAMES
    if unknown:
        warnings.warn(
            f"Unknown parameter(s) ignored for {provider}: {sorted(unknown)}. "
            f"Valid: {sorted(forwarded)}",
            stacklevel=3,
        )
    options = {name: value for name, value in kwargs.items() if name in _OPTION_NAMES}
    params = {name: value for name, value in kwargs.items() if name in forwarded}
    return Options(**options, params=params)


def _named_stop(kwargs: Mapping[str, Any], forwarded: frozenset[str]) -> Mapping[str, Any]:
    """``kwargs`` with the stop sequences under the name ``forwarded`` has for them."""
    for given, taken in (("stop", "stop_sequences"), ("stop_sequences", "stop")):
        stop = kwargs.get(given)
        if stop is not None and given not in forwarded and taken in forwarded:
            sequences = [stop] if isinstance(stop, str) else stop
            return {taken: sequences, **{k: v for k, v in kwargs.items() if k != given}}
    return kwargs


_JSON_FENCE = re.compile(r"```(?:json)?\s*\n?(.*?)\n?\s*```", re.DOTALL)


def json_of(text: str) -> Any:
    """The JSON value of ``text``, or of a Markdown code fence in it; raises ``ValueError``."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        fenced = _JSON_FENCE.search(text)
        if fenced is None:
            raise
        return json.loads(fenced.group(1).strip())


def parse_structured(text: str, schema: OutputSchema) -> Any:
    """``text`` as the structured output ``schema`` asks for, validated into its model if any.

    JSON inside a Markdown code fence is accepted. ``None`` when the text holds no JSON; the plain
    data when it does not validate against the schema's Pydantic model. ``Response.parse_error``
    says so in both cases.
    """
    try:
        data = json_of(text.strip())
    except ValueError:
        logger.warning("Failed to parse structured output as JSON")
        return None
    if schema.model_class is None:
        return data
    try:
        return cast("Any", schema.model_class).model_validate(data)
    except Exception:
        logger.warning("Failed to validate structured output against schema")
        return data


def _parse_error(response: Response, schema: OutputSchema | None) -> str:
    """Why an answer that should fit ``schema`` does not; empty when it does, when none was asked
    for, and for a turn that calls tools instead of answering."""
    if schema is None or response.tool_calls:
        return ""
    model = schema.model_class
    if response.parsed is not None and (model is None or isinstance(response.parsed, model)):
        return ""
    if not response.text:
        return f"the answer has no text (stop reason: {response.stop_reason or 'none given'})"
    try:
        data = json_of(response.text)
        if model is not None:
            cast("Any", model).model_validate(data)
    except Exception as exc:
        return f"the answer does not fit the schema {schema.name!r}: {exc}"
    return ""  # the JSON value null


def merge_system_prompts(*parts: str | None) -> str | None:
    """Join system prompts in order, separated by a blank line.

    Adapters call this with the ``system=`` argument first, then the text of the
    ``system()`` messages, so neither source replaces the other. ``None`` and empty
    parts are skipped; ``None`` is returned when nothing is left. A part that is not
    a string (provider-native content blocks from untyped callers) cannot be joined
    as text: the first non-empty part is then returned unchanged.
    """
    kept = [part for part in parts if part]
    if not kept:
        return None
    if len(kept) == 1 or not all(isinstance(part, str) for part in kept):
        return kept[0]
    return "\n\n".join(kept)


def system_content_text(content: Any) -> str:
    """The text of a ``system()`` message.

    A system prompt is text: its content is a string, or a list of text parts (strings and
    ``cache()`` parts) joined by a blank line. Only the Anthropic adapter keeps a cache part's
    marker; the others send its text.

    Raises:
        RequestError: The content holds an image, a document, or anything else that is not text.
    """
    parts = content_parts(content)
    if isinstance(parts, str):
        return parts
    return "\n\n".join(text for part in parts if (text := _system_part_text(part)))


def _system_part_text(part: Any) -> str:
    if isinstance(part, ImagePart | DocumentPart):
        raise RequestError(
            f"a system message takes text or cache() parts, not {type(part).__name__}; "
            "send images and documents in a user message"
        )
    return part_text(part)


def image_prompt(request: Request) -> tuple[str, list[ImagePart]]:
    """The prompt and the input images of an image generation (``request.image`` is set).

    ``LLM.generate_image`` sends one user message of text and ``image()`` parts and no options;
    what a middleware adds beyond that is refused rather than dropped.
    """
    if request.kwargs:
        raise RequestError(
            f"an image generation takes no call options, got {sorted(request.kwargs)}"
        )
    if request.system or request.tools:
        raise RequestError("an image generation takes no system prompt and no tools")
    texts: list[str] = []
    images: list[ImagePart] = []
    for message in request.messages:
        if message.get("role") != "user":
            raise RequestError("an image generation takes user messages only")
        content = message.get("content")
        for part in [content] if isinstance(content, str) else content or []:
            if isinstance(part, str):
                texts.append(part)
            elif isinstance(part, ImagePart):
                images.append(part)
            else:
                raise RequestError(
                    "an image generation takes text and image(...) parts, not "
                    f"{type(part).__name__}"
                )
    prompt = "\n\n".join(text for text in texts if text.strip())
    if not prompt:
        raise RequestError("an image generation needs a prompt")
    return prompt, images


def parse_tool_args(raw_args: str | dict[str, Any], *, cut: bool = False) -> dict[str, Any]:
    """Parse tool call arguments (may be JSON string or dict); empty text and ``null`` are a call
    without arguments, as an OpenAI-compatible server may send for a tool that takes none. What is
    not a JSON object is kept as an :class:`UnreadInput`, which runs no tool; so is the empty text
    of a call that was ``cut``, whose arguments were still to come."""
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str) and not raw_args.strip():
        return UnreadInput(_raw=raw_args) if cut else {}
    try:
        args = json.loads(raw_args)
    except (json.JSONDecodeError, TypeError):
        return UnreadInput(_raw=raw_args)
    if args is None:
        return {}
    return args if isinstance(args, dict) else UnreadInput(_raw=raw_args)


def strict_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of ``schema`` in OpenAI's strict subset, as the SDK's ``parse()`` helpers do.

    Strict mode rejects an object without ``additionalProperties: false`` or with properties
    missing from ``required``, which is what ``model_json_schema()`` produces for any model with
    a default. Every object is closed and lists all its properties as required (a field with a
    default is then always sent, and validates), ``default: null`` is dropped (the field stays
    nullable), and a ``$ref`` with sibling keys is inlined. Both OpenAI adapters send it: Chat
    Completions in ``response_format``, the Responses API in ``text.format``.
    """
    root = copy.deepcopy(schema)
    return _strict_node(root, root, frozenset())


def _strict_node(
    node: dict[str, Any], root: dict[str, Any], inlining: frozenset[str]
) -> dict[str, Any]:
    for key in ("$defs", "definitions"):
        _strict_values(node.get(key), root, inlining)
    if node.get("type") == "object":
        node.setdefault("additionalProperties", False)
    properties = node.get("properties")
    if isinstance(properties, dict):
        node["required"] = list(properties)
        _strict_values(properties, root, inlining)
    items = node.get("items")
    if isinstance(items, dict):
        node["items"] = _strict_node(items, root, inlining)
    for key in ("anyOf", "allOf"):
        variants = node.get(key)
        if isinstance(variants, list):
            node[key] = [_strict_variant(v, root, inlining) for v in variants]
    all_of = node.get("allOf")
    if isinstance(all_of, list) and len(all_of) == 1 and isinstance(all_of[0], dict):
        node.update(node.pop("allOf")[0])
    if "default" in node and node["default"] is None:
        node.pop("default")
    return _inline_ref(node, root, inlining)


def _strict_values(mapping: object, root: dict[str, Any], inlining: frozenset[str]) -> None:
    """Make each schema among the values of ``mapping`` (properties, definitions) strict."""
    if isinstance(mapping, dict):
        for name, value in mapping.items():
            mapping[name] = _strict_variant(value, root, inlining)


def _strict_variant(value: object, root: dict[str, Any], inlining: frozenset[str]) -> object:
    return _strict_node(value, root, inlining) if isinstance(value, dict) else value


def _inline_ref(
    node: dict[str, Any], root: dict[str, Any], inlining: frozenset[str]
) -> dict[str, Any]:
    """``node`` with its ``$ref`` inlined when the reference has sibling keys.

    A ref already being inlined is a cycle (a model that holds itself): it stays a reference.
    """
    ref = node.get("$ref")
    if not isinstance(ref, str) or len(node) == 1 or not ref.startswith("#/") or ref in inlining:
        return node
    resolved: Any = root
    for part in ref[2:].split("/"):
        resolved = resolved.get(part) if isinstance(resolved, dict) else None
    if not isinstance(resolved, dict):
        return node
    # A copy, so the definition never ends up containing itself; the node's keys win.
    inlined = {**copy.deepcopy(resolved), **node}
    inlined.pop("$ref")
    return _strict_node(inlined, root, inlining | {ref})
