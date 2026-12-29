"""One admission, dispatch, recovery and terminal transition per physical LLM attempt."""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import logging
import threading
import time
import weakref
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from ai_arch_toolkit.core._concurrency import inference_slot
from ai_arch_toolkit.core._content import CachePart, DocumentPart, ImagePart
from ai_arch_toolkit.core._exceptions import (
    APIError,
    Delivery,
    ProviderError,
    RequestError,
    UnpricedModelError,
)
from ai_arch_toolkit.core._images import ImageRequest
from ai_arch_toolkit.core._input_bound import media_tokens, replayed_tokens, text_tokens
from ai_arch_toolkit.core._metering._admission import AdmissionDenied, RequestSizing
from ai_arch_toolkit.core._metering._cost import Cost
from ai_arch_toolkit.core._metering._money import Money
from ai_arch_toolkit.core._metering._operation import MeterOperation, OperationRequest
from ai_arch_toolkit.core._metering._scope import MeterScope, current_meter, current_span_id
from ai_arch_toolkit.core._middleware import Request, _run_aafter, _run_abefore, _run_on_error
from ai_arch_toolkit.core._parts import whole_text
from ai_arch_toolkit.core._pricing import pricing
from ai_arch_toolkit.core._providers._base import Answer, BaseProvider
from ai_arch_toolkit.core._response import (
    Attempt,
    Response,
    StreamEvent,
    ThinkingBlock,
    UnreadInput,
    Usage,
)
from ai_arch_toolkit.core._retry import _wait_before_retry
from ai_arch_toolkit.core._stream_lifecycle import close_async

if TYPE_CHECKING:
    from ai_arch_toolkit.core._llm import LLM

logger = logging.getLogger(__name__)
type Path = Literal["complete", "stream", "stream_events"]
type Item = str | StreamEvent  # what a stream delivers
type Phase = Literal["pending", "running", "completed", "settled", "failed", "aborted"]

_OPTIONS: dict[str, Any] = {
    "thinking": False,
    "thinking_effort": None,
    "thinking_budget": None,
    "output_schema": None,
    "tool_choice": None,
    "json_mode": False,
    "logprobs": False,
}


def _same_value(left: object, right: object) -> bool:
    try:
        return left is right or bool(left == right)
    except Exception:
        return False


@dataclass(frozen=True, slots=True)
class Arguments:
    """Explicit call arguments; fallback defaults belong to the candidate LLM.

    ``image`` is set on an image generation, which takes no other option.
    """

    options: dict[str, Any]
    extra: dict[str, Any]
    image: ImageRequest | None = None

    def rewritten(self, before: Request, after: Request) -> Arguments:
        if after.image is not None:
            return Arguments({}, {}, after.image)
        options, extra = dict(self.options), dict(self.extra)
        for key in before.kwargs.keys() - after.kwargs.keys():
            if key in options:
                options[key] = _OPTIONS[key]
            else:
                extra.pop(key, None)
        for key, value in after.kwargs.items():
            if key in before.kwargs and _same_value(before.kwargs[key], value):
                continue
            if key in options:
                options[key] = value
            else:
                extra[key] = value
        return Arguments(options, extra)


def _is_media(part: object) -> bool:
    """Whether a content part is an image or a document rather than text."""
    if isinstance(part, ImagePart | DocumentPart):
        return True
    return isinstance(part, dict) and part.get("type") not in (None, "text")


@dataclass(slots=True)
class _Size:
    """What a request's content measures: its serialized text's characters (media sources left
    out), its image and document parts, and the most input tokens it all takes."""

    chars: int = 0
    media: int = 0
    tokens: int = 0
    long_cache: bool = False  # a part asks for the one-hour cache

    def add(self, value: object) -> None:
        text = str(value)
        self.chars += len(text)
        self.tokens += text_tokens(text)


def _request_size(request: Request) -> _Size:
    size = _Size()
    size.add(request.system or "")
    for message in request.messages:
        content = message.get("content")
        parts = content if isinstance(content, list | tuple) else []
        media = [part for part in parts if _is_media(part)]
        size.media += len(media)
        size.tokens += sum(media_tokens(part) for part in media)
        size.long_cache |= any(isinstance(part, CachePart) and part.ttl == "1h" for part in parts)
        text = {key: value for key, value in message.items() if key != "_raw"}
        if media:
            text["content"] = [part for part in parts if not _is_media(part)]
        size.add(text)
        for call in message.get("tool_calls") or ():  # the printed form of these hides their text
            if isinstance(call, dict) and isinstance(unread := call.get("input"), UnreadInput):
                size.add(dict(unread))
        if (raw := message.get("_raw")) is not None:
            size.chars += len(str(raw))
            size.tokens += replayed_tokens(raw)
    if request.tools:
        size.add(request.tools)
    schema = request.kwargs.get("output_schema")
    if schema is not None:
        size.add(schema)
    return size


def request_facts(
    owner: LLM,
    request: Request,
    prepared: object,
    mode: Literal["complete", "stream"],
    scope: MeterScope,
    *,
    sized: bool = False,
    parent_span_id: str | None = None,
) -> OperationRequest:
    """Build neutral facts about ``request``, as the adapter ``prepared`` it, stringifying content
    only for strict admission or a soft failure."""
    controller = scope.controller
    # A shared cost ceiling holds every call's worst case, which needs the size (D57).
    wants_size = sized or (scope.shared is not None and scope.shared.bounds_cost)
    if controller is not None and not wants_size:
        wants_size = (
            controller.wants_request_size()
            if isinstance(controller, RequestSizing) and callable(controller.wants_request_size)
            else True
        )
    size = _request_size(request) if wants_size else None
    return OperationRequest(
        kind="llm",
        parent_span_id=parent_span_id or current_span_id() or scope.run_span_id,
        mode=mode,
        model=owner._model,
        provider=owner._provider_name,
        declared_max_output_tokens=_max_output_tokens(owner, request, prepared),
        declared_images=request.image.n if request.image is not None else 0,
        declared_image_tokens=(
            owner._provider.image_token_bound(request.image) if request.image is not None else None
        ),
        content_size_hint=size.chars if size is not None else None,
        non_text_parts=size.media if size is not None else 0,
        input_token_bound=size.tokens if size is not None else None,
        long_cache_writes=size is not None and size.long_cache,
        has_server_tools=bool(request.tools) and any(t.get("_server_tool") for t in request.tools),
    )


def _max_output_tokens(owner: LLM, request: Request, prepared: object) -> int | None:
    """The output limit the adapter sends (``None`` without one), or, for an image generation,
    the text and thinking its model can bill beside the images."""
    if request.image is not None:
        return owner._provider.image_text_token_bound(request.image)
    return owner._provider.output_token_bound(prepared)


def _require_price(scope: MeterScope, facts: OperationRequest) -> None:
    """D16: a metered call is priceable before anything is sent (server tools are C05's)."""
    pricer = scope.pricer or pricing
    try:
        known = pricer.price(dataclasses.replace(facts, has_server_tools=False), Usage())
    except Exception as exc:
        raise _unpriced(scope, facts.model) from exc
    if known.kind != "known":
        raise _unpriced(scope, facts.model)


def _unpriced(scope: MeterScope, model: str | None) -> UnpricedModelError:
    source = "the scope's pricer has" if scope.pricer is not None else "the pricing table has"
    return UnpricedModelError(
        f"No price for model {model!r}: {source} none, and a metered call needs one before it "
        f"is sent. Register it with pricing.register({model!r}, ModelPricing(input=..., "
        "output=...)) in USD per 1M tokens; a local model registers zero: "
        f"pricing.register({model!r}, ModelPricing())."
    )


_UNREPORTED = "the provider reported no usage"


def _settlement_cost(scope: MeterScope, request: OperationRequest, answer: Answer) -> Cost | None:
    """The delivered attempt's cost, or ``None`` when the provider reported neither its usage nor
    its cost: the meter then bounds it as a failure that may have been billed (D67)."""
    pricer = scope.pricer or pricing
    response = answer.response
    if pricer is pricing and response.provider_cost is not None:
        return Cost.known(Money.from_usd(response.provider_cost))
    if not answer.usage_reported:
        return None
    return _priced(scope, request, response.usage)


def _priced(scope: MeterScope, request: OperationRequest, usage: Usage) -> Cost:
    """The scope's price for ``usage``; a pricer that fails or estimates gives an unknown cost."""
    pricer = scope.pricer or pricing
    try:
        cost = pricer.price(request, usage)
    except Exception:
        logger.exception("pricer raised while settling an LLM attempt")
        return Cost.unknown("pricer raised")
    if cost.kind == "estimated":
        return Cost.unknown("pricer returned an estimate at settle")
    return cost


def prepare(provider: BaseProvider[Any, Any], request: Request) -> object:
    """The sole preparation boundary: an image generation or a completion."""
    request = dataclasses.replace(
        request,
        messages=whole_text(request.messages),
        system=whole_text(request.system),
        tools=whole_text(request.tools),
    )
    try:
        if request.image is not None:
            return provider.prepare_image(request)
        return provider.prepare(request)
    except ProviderError:
        raise
    except Exception as exc:  # it only reads the request, so the request is what is wrong
        raise RequestError(f"the request could not be built: {exc!r}") from exc


def dispatch(
    provider: BaseProvider[Any, Any], prepared: object, path: Path
) -> AsyncIterator[StreamEvent | Answer]:
    """The sole provider boundary: the answer alone for complete, events then it for streams."""
    if path == "complete":

        async def answer() -> AsyncIterator[StreamEvent | Answer]:
            yield await provider.complete(prepared)

        return answer()
    return provider.stream(prepared)


def _partial(events: Sequence[StreamEvent], model: str, text: str) -> Response:
    """What an unfinished stream gave: the consumed text, and the thinking, tool calls and
    finished images seen.

    Consecutive ``partial`` thinking fragments form one block. Usage and cost stay unknown.
    """
    thinking: list[str] = []
    joining = False
    for event in events:
        if event.kind == "thinking" and event.thinking is not None:
            if joining and event.partial:
                thinking[-1] += event.thinking.text
            else:
                thinking.append(event.thinking.text)
            joining = event.partial
    return Response(
        text=text,
        thinking=tuple(ThinkingBlock(text=block) for block in thinking),
        tool_calls=tuple(event.tool_call for event in events if event.tool_call is not None),
        images=tuple(
            event.image for event in events if event.image is not None and not event.partial
        ),
        model=model,
    )


class _PhysicalAttempt:
    """Thread-safe ownership of a reservation and its single physical outcome."""

    def __init__(
        self,
        execution: Execution,
        owner: LLM,
        request: Request,
        prepared: object,
        retry_number: int,
    ) -> None:
        self.execution = execution
        self.owner = owner
        self.request = request
        self.prepared = prepared
        self.retry_number = retry_number
        self.phase: Phase = "pending"
        self.op: MeterOperation | None = None
        self.facts: OperationRequest | None = None
        self.seen: list[StreamEvent] = []
        self.answer: Answer | None = None
        self.record: Attempt | None = None
        self.started_at = 0.0
        self._reserve()

    def _reserve(self) -> None:
        scope = self.execution.scope
        if scope is None:
            return
        mode = "complete" if self.execution.path == "complete" else "stream"
        facts = request_facts(
            self.owner,
            self.request,
            self.prepared,
            mode,
            scope,
            parent_span_id=self.execution.parent_span_id,
        )

        def sized_facts() -> OperationRequest:
            return request_facts(
                self.owner,
                self.request,
                self.prepared,
                mode,
                scope,
                sized=True,
                parent_span_id=facts.parent_span_id,
            )

        _require_price(scope, facts)
        op = scope.open(facts, failure_request=sized_facts)
        with self.execution.lock:
            if self.phase == "aborted":
                op.abort()
            else:
                self.op, self.facts = op, facts

    def refresh(self, request: Request, prepared: object) -> None:
        self.request, self.prepared = request, prepared
        scope = self.execution.scope
        if scope is None or self.facts is None:
            return
        facts = request_facts(
            self.owner,
            request,
            prepared,
            "stream",
            scope,
            parent_span_id=self.facts.parent_span_id,
        )
        if facts == self.facts:
            return
        with self.execution.lock:
            if self.phase != "pending":
                return
            if self.op is not None:
                self.op.abort()
        self._reserve()

    def start(self) -> bool:
        with self.execution.lock:
            if self.phase != "pending":
                return False
            self.started_at = time.time()
            if self.op is not None:
                self.op.mark_started()
            self.phase = "running"
            return True

    def _record(
        self, response: Response | None = None, error: BaseException | None = None
    ) -> Attempt:
        return Attempt(
            model=self.owner._model,
            status="ok" if error is None else "failed",
            usage=response.usage if response is not None else _reported_usage(error),
            error=str(error) if error is not None else None,
            error_type=type(error).__name__ if error is not None else None,
            status_code=error.status_code if isinstance(error, APIError) else None,
            duration=time.time() - self.started_at,
            timestamp=self.started_at,
            retry_number=self.retry_number,
        )

    def finish(self, answer: Answer) -> None:
        with self.execution.lock:
            if self.phase != "running":
                return
            self.phase, self.answer = "completed", answer
            self.record = self._record(response=answer.response)

    def settle(self) -> None:
        scope = self.execution.scope
        with self.execution.lock:
            if self.phase != "completed" or self.answer is None:
                return
            answer = self.answer
        cost = _settlement_cost(scope, self.facts, answer) if scope and self.facts else None
        with self.execution.lock:
            if self.phase != "completed":
                return
            if self.op is not None:
                if cost is None:
                    self.op.settle_unmeasured(usage=answer.response.usage, reason=_UNREPORTED)
                else:
                    self.op.settle(usage=answer.response.usage, cost=cost)
            self.phase = "settled"

    def fail(self, error: BaseException) -> None:
        reported = _reported_usage(error)
        scope = self.execution.scope
        cost = (
            _priced(scope, self.facts, reported)
            if reported is not None and scope and self.facts
            else None
        )
        with self.execution.lock:
            if self.phase not in ("pending", "running", "completed"):
                return
            if self.phase == "pending":
                if self.op is not None:
                    self.op.abort()
                self.phase = "aborted"
                return
            self.phase = "failed"
            self.record = self._record(error=error)
            if self.op is not None:
                delivery: Delivery = (
                    error.delivery if isinstance(error, ProviderError) else "indeterminate"
                )
                self.op.fail(delivery, usage=reported, cost=cost)

    def drop(self) -> None:
        """Release the hold of a stream that was let go before anything was sent."""
        if self.phase == "pending":
            self.phase = "aborted"
            if self.op is not None:
                self.op.drop()

    def abandon(self) -> None:
        self.fail(StreamAbandoned("stream abandoned before consumption finished"))


def _reported_usage(error: BaseException | None) -> Usage | None:
    """The usage a provider reported for a failed request, if it reported any."""
    return error.usage if isinstance(error, ProviderError) else None


class StreamAbandoned(Exception):
    """A caller stopped consuming a physical stream."""


class _Chain:
    """Middleware around one candidate and its fallback chain, with shared attempt history."""

    def __init__(
        self,
        execution: Execution,
        owner: LLM,
        request: Request,
        arguments: Arguments,
        prepared: object | None = None,
    ) -> None:
        self.execution, self.owner = execution, owner
        self.request, self.arguments = request, arguments
        self.prepared = prepared
        self.response: Response | None = None
        self.begun: list[Any] = []  # middleware whose ``before`` ran and whose ``after`` did not

    async def items(self, pending: _PhysicalAttempt | None = None) -> AsyncIterator[Item]:
        """The candidate's items between its middleware's hooks; a failure is told to them."""
        try:
            async with _managed(self._items(pending)) as source:
                async for item in source:
                    yield item
        except BaseException as error:
            await _run_on_error(self.begun, self.request, error)
            raise

    async def _items(self, pending: _PhysicalAttempt | None) -> AsyncIterator[Item]:
        execution = self.execution
        execution.visited.add(id(self.owner))
        before = dataclasses.replace(self.request, kwargs=dict(self.request.kwargs))
        for middleware in self.owner._middleware:
            self.request = await _run_abefore([middleware], self.request)
            self.begun.append(middleware)
        # A rewritten request is prepared again; a refusal releases a stream's reservation.
        if self.prepared is None or self.owner._middleware:
            self.prepared = prepare(self.owner._provider, self.request)
        if pending is not None:
            pending.refresh(self.request, self.prepared)
        try:
            async with _managed(
                execution._retry_items(self.owner, self.request, self.prepared, pending)
            ) as source:
                async for item in source:
                    yield item
            assert execution.active is not None and execution.active.answer is not None
            self.response = execution.active.answer.response
        except self.owner._fallback_on as error:
            if not execution.can_recover(error):
                raise
            async with _managed(self._fallback_items(before, error)) as source:
                async for item in source:
                    yield item
        assert self.response is not None
        # Transport exhaustion is not acknowledgement by a sync consumer. When there are after
        # hooks, however, their established contract observes the already-settled response.
        if execution.path == "complete" or self.owner._middleware:
            assert execution.active is not None
            execution.active.settle()
        self.response = dataclasses.replace(self.response, attempts=execution.attempts())
        while self.begun:
            await self._finish(self.begun.pop())

    async def _finish(self, middleware: Any) -> None:
        """Run one ``after``. One that is cancelled did not finish, so it is still told."""
        assert self.response is not None
        try:
            self.response = await _run_aafter([middleware], self.request, self.response)
        except asyncio.CancelledError:
            self.begun.append(middleware)
            raise

    async def _fallback_items(self, before: Request, error: Exception) -> AsyncIterator[Item]:
        arguments = self.arguments.rewritten(before, self.request)
        for owner in self.owner._fallbacks:
            if id(owner) in self.execution.visited:
                continue
            try:
                request = owner._prepare_call(
                    self.request.messages, self.request.system, self.request.tools, arguments
                )
                candidate = _Chain(self.execution, owner, request, arguments)
                async with _managed(candidate.items()) as source:
                    async for item in source:
                        yield item
                self.response = candidate.response
                return
            except RequestError as refused:
                # This model does not take the request; the next one may. A model the meter
                # cannot price is the run's configuration, not the request's.
                if isinstance(refused, UnpricedModelError) or self.execution.delivered:
                    raise
                logger.warning("fallback %s refused the request: %s", owner._model, refused)
                error.add_note(f"fallback {owner._model} refused the request: {refused}")
            except self.owner._fallback_on as next_error:
                if not self.execution.can_recover(next_error):
                    raise
                error = next_error
        raise error


class Execution:
    """A call's explicit lifecycle, shared by complete, both streams and sync wrappers."""

    def __init__(
        self,
        owner: LLM,
        request: Request,
        arguments: Arguments,
        path: Path,
        *,
        whole_slot: bool = False,
    ) -> None:
        self.path: Path = path
        # A stream read by code that yields to no one (``complete`` into an LLM event sink) holds
        # its inference slot to the end, as a complete call does (D54).
        self.whole_slot = whole_slot
        self.scope = current_meter()
        self.parent_span_id = current_span_id() or (self.scope.run_span_id if self.scope else None)
        self.lock = threading.RLock()
        self.visited: set[int] = set()
        self.physical: list[_PhysicalAttempt] = []
        self.active: _PhysicalAttempt | None = None
        self.delivered = False
        self.closed = False
        prepared = self._first_prepared(owner, request, path)
        self.chain = _Chain(self, owner, request, arguments, prepared)
        self.pending = (
            self._admit(owner, request, prepared, 0)
            if path != "complete" and prepared is not None
            else None
        )

    @staticmethod
    def _first_prepared(owner: LLM, request: Request, path: Path) -> object | None:
        """The request as given, prepared: a refused one opens no operation. Middleware may
        rewrite it, so what an ``LLM`` with some sends is prepared after its hooks; here only a
        stream's is, to hold its cost from the start, and a refusal waits for them."""
        if not owner._middleware:
            return prepare(owner._provider, request)
        if path == "complete":
            return None
        try:
            return prepare(owner._provider, request)
        except RequestError:
            return None

    def _admit(
        self, owner: LLM, request: Request, prepared: object, retry_number: int
    ) -> _PhysicalAttempt:
        attempt = _PhysicalAttempt(self, owner, request, prepared, retry_number)
        with self.lock:
            self.physical.append(attempt)
            self.active = attempt
            if self.closed:
                attempt.abandon()
        return attempt

    def can_recover(self, error: BaseException) -> bool:
        return (
            not self.delivered
            and not self.closed
            and not isinstance(error, AdmissionDenied | RequestError)
        )

    async def _physical_items(self, attempt: _PhysicalAttempt) -> AsyncIterator[Item]:
        source: AsyncIterator[StreamEvent | Answer] | None = None
        try:
            async with contextlib.AsyncExitStack() as slot:
                await slot.enter_async_context(inference_slot())
                if not attempt.start():
                    raise StreamAbandoned("stream abandoned before its attempt started")
                source = dispatch(attempt.owner._provider, attempt.prepared, self.path)
                item = await anext(source, None)
                if not self.whole_slot:
                    await slot.aclose()  # released before the caller-controlled yields
                while item is not None:
                    if isinstance(item, Answer):
                        attempt.finish(item)
                    else:
                        attempt.seen.append(item)
                        if (view := self._view(item)) is not None:
                            self.delivered = True
                            yield view
                    item = await anext(source, None)
        except BaseException as error:
            attempt.fail(error)
            raise
        finally:
            await close_async(source)

    def _view(self, event: StreamEvent) -> Item | None:
        """What this call's consumer receives of an event: all of it, its text, or nothing."""
        if self.path == "stream_events":
            return event
        if self.path == "stream" and event.kind == "text" and event.text:
            return event.text
        return None

    async def _retry_items(
        self,
        owner: LLM,
        request: Request,
        prepared: object,
        pending: _PhysicalAttempt | None,
    ) -> AsyncIterator[Item]:
        retries = owner._retry.max_retries if owner._retry else 0
        for retry_number in range(retries + 1):
            attempt = (
                pending
                if retry_number == 0 and pending
                else self._admit(owner, request, prepared, retry_number)
            )
            try:
                async with _managed(self._physical_items(attempt)) as source:
                    async for item in source:
                        yield item
                return
            except Exception as error:
                if not self.can_recover(error) or owner._retry is None:
                    raise
                if not await _wait_before_retry(error, retry_number, owner._retry):
                    raise

    def stream(self) -> AsyncIterator[Item]:
        """The call's :meth:`items` for a caller to iterate, or to let go: a generator nobody
        starts never runs its ``finally``, so its hold is released when it is collected."""
        items = self.items()
        if self.pending is not None:
            weakref.finalize(items, self.pending.drop).atexit = False
        return items

    async def items(self) -> AsyncIterator[Item]:
        finished = False
        try:
            async with _managed(self.chain.items(self.pending)) as source:
                async for item in source:
                    yield item
            finished = True
        finally:
            if not finished:
                self.abandon()

    async def complete(self) -> Response:
        async for _ in self.items():
            pass
        return self.finalize("")

    def abandon(self) -> None:
        with self.lock:
            self.closed = True
            if self.active is not None:
                self.active.abandon()

    def finalize(self, text: str) -> Response:
        with self.lock:
            active = self.active
        if active is not None:
            active.settle()
        with self.lock:
            response = None if self.closed else self.chain.response
        if response is None:
            model = active.owner._model if active is not None else self.chain.owner._model
            response = _partial(active.seen if active is not None else (), model, text)
        attempts = self.attempts()
        return (
            response
            if response.attempts == attempts
            else dataclasses.replace(response, attempts=attempts)
        )

    def attempts(self) -> tuple[Attempt, ...]:
        with self.lock:
            return tuple(attempt.record for attempt in self.physical if attempt.record is not None)


@asynccontextmanager
async def _managed(iterator: AsyncIterator[Item]) -> AsyncIterator[AsyncIterator[Item]]:
    """A delegating generator owns and closes the source it forwards."""
    try:
        yield iterator
    finally:
        await close_async(iterator)


def _item_text(item: Item) -> str:
    if isinstance(item, StreamEvent):
        return item.text if item.kind == "text" else ""
    return item.text if isinstance(item, Response) else item
