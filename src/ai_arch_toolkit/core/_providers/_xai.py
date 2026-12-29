"""xAI provider — Grok through the gRPC ``xai-sdk``, in the provider contract."""

from __future__ import annotations

import base64
import dataclasses
import json
import logging
import math
import warnings
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Required, TypedDict, cast, get_args

from ai_arch_toolkit.core._content import DocumentPart, ImagePart
from ai_arch_toolkit.core._exceptions import (
    APIError,
    ProviderError,
    ProviderTimeout,
    RateLimitError,
    RequestError,
    ResponseError,
    TransportError,
)
from ai_arch_toolkit.core._images import ImageRequest
from ai_arch_toolkit.core._middleware import Request
from ai_arch_toolkit.core._model_id import family, lookup
from ai_arch_toolkit.core._parts import (
    assistant_text,
    content_parts,
    data_url,
    image_media_type,
    json_text,
    media_type,
    part_text,
    result_text,
    web_url,
)
from ai_arch_toolkit.core._providers._base import (
    DRAWS_ONLY,
    EVERY_TOOL_CHOICE,
    AdapterFacts,
    BaseProvider,
    CallPieces,
    Done,
    LoopAwareClientCache,
    Options,
    Prepared,
    image_prompt,
    mark_dispatched,
    merge_system_prompts,
    ordered_efforts,
    parse_options,
    parse_structured,
    parse_tool_args,
    refused_or_unread,
    system_content_text,
)
from ai_arch_toolkit.core._providers._imports import require_sdk
from ai_arch_toolkit.core._response import (
    GeneratedImage,
    OutputSchema,
    Response,
    StreamEvent,
    ThinkingBlock,
    ToolCall,
    Usage,
    _uncached_input_tokens,
)

with require_sdk("xai"):
    import grpc  # an xai-sdk dependency
    import xai_sdk
    from xai_sdk import chat as xai_chat
    from xai_sdk.aio.chat import Chat
    from xai_sdk.aio.chat import Client as ChatClient
    from xai_sdk.aio.image import ImageResponse
    from xai_sdk.proto import chat_pb2, usage_pb2
    from xai_sdk.types.chat import AgentCount, ReasoningEffort, ToolMode
    from xai_sdk.types.image import ImageAspectRatio, ImageQuality, ImageResolution

logger = logging.getLogger(__name__)

# SDK parameters forwarded as the caller gave them.
_FORWARDED = frozenset(
    {
        "temperature",
        "top_p",
        "max_tokens",
        "stop",
        "frequency_penalty",
        "presence_penalty",
        "seed",
        "agent_count",
    }
)
# Refused with an error by xAI's reasoning models
# (https://docs.x.ai/developers/model-capabilities/text/reasoning).
_NOT_WHILE_REASONING = ("stop", "presence_penalty", "frequency_penalty")
_EFFORTS = frozenset({"low", "medium", "high", "xhigh"})
# The multi-agent model runs 4 agents at low and medium effort, 16 at high and xhigh
# (https://docs.x.ai/developers/model-capabilities/text/multi-agent).
_AGENTS: dict[str, AgentCount] = {"low": 4, "medium": 4, "high": 16, "xhigh": 16}

# Transparent gRPC retries off: LLM(RetryConfig(...)) owns retries, so each physical attempt is
# metered and audited.
_CHANNEL_OPTIONS = [("grpc.enable_retries", 0)]

# The HTTP status of each gRPC code
# (https://github.com/googleapis/googleapis/blob/master/google/rpc/code.proto).
_HTTP_STATUS: dict[grpc.StatusCode, int] = {
    grpc.StatusCode.CANCELLED: 499,
    grpc.StatusCode.UNKNOWN: 500,
    grpc.StatusCode.INVALID_ARGUMENT: 400,
    grpc.StatusCode.NOT_FOUND: 404,
    grpc.StatusCode.ALREADY_EXISTS: 409,
    grpc.StatusCode.PERMISSION_DENIED: 403,
    grpc.StatusCode.UNAUTHENTICATED: 401,
    grpc.StatusCode.FAILED_PRECONDITION: 400,
    grpc.StatusCode.ABORTED: 409,
    grpc.StatusCode.OUT_OF_RANGE: 400,
    grpc.StatusCode.UNIMPLEMENTED: 501,
    grpc.StatusCode.INTERNAL: 500,
    grpc.StatusCode.DATA_LOSS: 500,
}


class _Create(TypedDict, total=False):
    """The ``chat.create`` arguments this adapter sends, in the SDK's own types."""

    model: Required[str]
    messages: Required[list[chat_pb2.Message]]
    max_tokens: int
    seed: int
    stop: list[str]
    temperature: float
    top_p: float
    frequency_penalty: float
    presence_penalty: float
    tools: list[chat_pb2.Tool]
    tool_choice: ToolMode | chat_pb2.ToolChoice
    response_format: chat_pb2.ResponseFormat
    reasoning_effort: ReasoningEffort
    agent_count: AgentCount


@dataclass(frozen=True, slots=True, kw_only=True)
class _Profile:
    """What one family of Grok models takes.

    ``efforts``: the ``reasoning_effort`` values the model documents (none: it takes no effort).
    ``reasons``: ``thinking`` is available, and ``stop`` and the penalties are refused.
    ``multi_agent``: the effort picks the number of agents; no ``max_tokens``, no client tools.
    """

    efforts: frozenset[str] = _EFFORTS
    reasons: bool = True
    multi_agent: bool = False


_CURRENT = _Profile()  # grok-4.7, grok-4.6, grok-4.5 (it serves xhigh as high), newer models
_GROK_4_3 = _Profile(efforts=_EFFORTS | {"none"})
_AUTO = _Profile(efforts=frozenset())  # reasons with no documented effort
_PLAIN = _Profile(efforts=frozenset(), reasons=False)
_MULTI_AGENT = _Profile(multi_agent=True)

# The families that differ from the current generation, a closed list: a model not listed (a new
# one) gets the current generation's rules. Efforts are those of each model's page
# (https://docs.x.ai/developers/models/grok-4.3 and the others); the ids retired on 2026-05-15
# are served by grok-4.3, the reasoning ones at low effort and the others at none
# (https://docs.x.ai/developers/migration/may-15-retirement).
# xAI's image models (grok-imagine-image, -2.0): image generation, not chat.
_IMAGE_FAMILIES = {"grok-imagine-image": True}

_PROFILES: dict[str, _Profile] = {
    "grok-4.3": _GROK_4_3,
    "grok-4.20-multi-agent": _MULTI_AGENT,
    **dict.fromkeys(
        (
            "grok-4.20",
            "grok-4.20-reasoning",
            "grok-4.20-0309-reasoning",
        ),
        _AUTO,
    ),
    **dict.fromkeys(("grok-4.20-non-reasoning", "grok-4.20-0309-non-reasoning"), _PLAIN),
    **dict.fromkeys(("grok-4", "grok-4-fast-reasoning", "grok-4-1-fast-reasoning"), _GROK_4_3),
    **dict.fromkeys(
        ("grok-3", "grok-4-fast-non-reasoning", "grok-4-1-fast-non-reasoning"), _PLAIN
    ),
}


def _profile_of(model: str) -> _Profile:
    found = lookup(model, _PROFILES)
    return found.value if found is not None else _CURRENT


# ---------------------------------------------------------------------------
# Request
# ---------------------------------------------------------------------------


# Grok models read images in a user turn, JPEG or PNG, up to 20 MiB, sent as a URL or as base64
# (https://docs.x.ai/developers/model-capabilities/images/understanding).
_IMAGE_TYPES = frozenset({"image/jpeg", "image/jpg", "image/png"})


def _user_content(content: Any) -> list[str | chat_pb2.Content]:
    """A user turn's text and images, in order, consecutive texts joined by a line; this adapter
    sends no documents to xAI."""
    given = content_parts(content)
    if isinstance(given, str):
        return [given]
    parts: list[str | chat_pb2.Content] = []
    texts: list[str] = []
    for part in given:
        if isinstance(part, ImagePart):
            if texts:
                parts.append("\n".join(texts))
                texts = []
            parts.append(xai_chat.image(_chat_image_url(part)))
        elif isinstance(part, DocumentPart):
            warnings.warn(
                "this adapter sends no documents to xAI; document part dropped", stacklevel=4
            )
        else:
            texts.append(part_text(part))
    if texts or not parts:
        parts.append("\n".join(texts))
    return parts


def _chat_image_url(part: ImagePart) -> str:
    """An image of a user turn; the bytes of one given inline must be a type Grok reads (a web
    URL's are fetched by xAI, and not checked here)."""
    if web_url(part) is None and (kind := media_type(part)) not in _IMAGE_TYPES:
        raise RequestError(f"xAI reads JPEG and PNG images, not {kind}")
    return _image_url(part)


def _assistant(msg: dict[str, Any]) -> chat_pb2.Message:
    """An assistant turn with all its tool calls."""
    text = assistant_text(msg.get("content"))
    calls = [
        chat_pb2.ToolCall(
            id=call.get("id", ""),
            type=chat_pb2.TOOL_CALL_TYPE_CLIENT_SIDE_TOOL,
            function=chat_pb2.FunctionCall(
                name=call.get("name", ""), arguments=json_text(call.get("input", {}))
            ),
        )
        for call in msg.get("tool_calls") or []
    ]
    return chat_pb2.Message(
        role=chat_pb2.MessageRole.ROLE_ASSISTANT,
        content=[chat_pb2.Content(text=text)] if text else [],
        tool_calls=calls,
    )


def _messages_to_sdk(messages: list[dict[str, Any]]) -> tuple[list[chat_pb2.Message], str | None]:
    """The SDK messages, and the text of the ``system()`` messages (sent as one system message).

    ``tool_use_id`` marks a tool result: each is its own message, with its call's id, in the order
    of the calls (https://docs.x.ai/docs/guides/function-calling).
    """
    sdk_messages: list[chat_pb2.Message] = []
    system: list[str] = []
    for msg in messages:
        role = msg.get("role", "user")
        if msg.get("tool_use_id"):
            content = result_text(msg.get("content", ""), "xAI")
            sdk_messages.append(xai_chat.tool_result(content, tool_call_id=msg["tool_use_id"]))
        elif role == "system":
            system.append(system_content_text(msg.get("content", "")))
        elif role == "assistant":
            sdk_messages.append(_assistant(msg))
        elif role == "user":
            sdk_messages.append(xai_chat.user(*_user_content(msg.get("content", ""))))
        elif role == "developer":
            text = system_content_text(msg.get("content", ""))
            sdk_messages.append(xai_chat.developer(text))
        else:
            raise RequestError(f"xAI has no {role!r} role")
    return sdk_messages, "\n\n".join(system) if system else None


def _tool_to_sdk(tool: dict[str, Any]) -> chat_pb2.Tool:
    """A function tool."""
    return xai_chat.tool(
        name=tool["name"],
        description=tool.get("description", ""),
        parameters=tool.get("input_schema", tool.get("parameters", {})),
    )


def _tool_choice(choice: str) -> ToolMode | chat_pb2.ToolChoice:
    if choice == "auto" or choice == "required" or choice == "none":
        return choice
    return xai_chat.required_tool(choice)


def _build_response_format(output_schema: OutputSchema) -> chat_pb2.ResponseFormat:
    """Build xAI ``response_format`` for structured output."""
    return chat_pb2.ResponseFormat(
        format_type=chat_pb2.FormatType.FORMAT_TYPE_JSON_SCHEMA,
        schema=json.dumps(output_schema.schema),
    )


# ---------------------------------------------------------------------------
# Response
# ---------------------------------------------------------------------------


# Image generation (https://docs.x.ai/developers/model-capabilities/images/generation): the
# aspect ratios and qualities the SDK converts, "1k" and "2k", up to 10 images, and up to 5 input
# images for an edit (https://docs.x.ai/developers/model-capabilities/images/multi-image-editing).
_IMAGE_RATIOS = frozenset(get_args(ImageAspectRatio))
_IMAGE_QUALITIES = frozenset(get_args(ImageQuality))
_IMAGE_RESOLUTIONS: dict[str, ImageResolution] = {"1K": "1k", "2K": "2k"}
_MAX_IMAGES = 10
_MAX_INPUT_IMAGES = 5


class _Sample(TypedDict, total=False):
    """The ``image.sample`` arguments, in the SDK's own types."""

    prompt: Required[str]
    model: Required[str]
    image_format: Required[Literal["base64"]]
    image_url: str
    image_urls: list[str]
    aspect_ratio: ImageAspectRatio
    resolution: ImageResolution
    quality: ImageQuality


@dataclass(frozen=True, slots=True)
class _ImageCall:
    """An image generation: ``image.sample``, or ``sample_batch`` for more than one image."""

    params: _Sample
    n: int


@dataclass(frozen=True, slots=True)
class _Images:
    """The images of one image generation (a batch's share one answer)."""

    generated: tuple[ImageResponse, ...]


type _Call = Prepared[Chat] | _ImageCall
type _Final = xai_chat.Response | _Images


def _image_url(part: ImagePart) -> str:
    """An input image as the SDK takes it: a URL, or base64 in a data URL."""
    return web_url(part) or data_url(part)


def _sample(model: str, request: Request) -> _ImageCall:
    """The ``image.sample`` arguments for an image generation, checked against xAI's rules."""
    options = request.image
    assert options is not None  # prepare_image is only called for image generations
    prompt, inputs = image_prompt(request)
    if not 1 <= options.n <= _MAX_IMAGES:
        raise RequestError(f"{model} returns at most {_MAX_IMAGES} images, not {options.n}")
    if len(inputs) > _MAX_INPUT_IMAGES:
        raise RequestError(f"{model} edits at most {_MAX_INPUT_IMAGES} input images")
    if options.output_format is not None:
        raise RequestError(f"{model} takes no output_format")
    params: _Sample = {"prompt": prompt, "model": model, "image_format": "base64"}
    _shape(params, model, options)
    if len(inputs) == 1:
        params["image_url"] = _image_url(inputs[0])
    elif inputs:
        params["image_urls"] = [_image_url(part) for part in inputs]
    return _ImageCall(params, options.n)


def _shape(params: _Sample, model: str, options: ImageRequest) -> None:
    """The aspect ratio, resolution and quality, in the values the SDK converts."""
    if options.aspect_ratio is not None:
        if options.aspect_ratio not in _IMAGE_RATIOS:
            raise RequestError(
                f"{model} takes aspect_ratio in {sorted(_IMAGE_RATIOS)}, not "
                f"{options.aspect_ratio!r}"
            )
        params["aspect_ratio"] = cast("ImageAspectRatio", options.aspect_ratio)
    if options.resolution is not None:
        if options.resolution not in _IMAGE_RESOLUTIONS:
            raise RequestError(
                f"{model} takes resolution '1K' or '2K', not {options.resolution!r}"
            )
        params["resolution"] = _IMAGE_RESOLUTIONS[options.resolution]
    if options.quality is not None:
        if options.quality not in _IMAGE_QUALITIES:
            raise RequestError(
                f"{model} takes quality in {sorted(_IMAGE_QUALITIES)}, not {options.quality!r}"
            )
        params["quality"] = cast("ImageQuality", options.quality)


def _images_response(final: _Images, model: str) -> Response:
    images = []
    for response in final.generated:
        if not response.respect_moderation:
            raise ResponseError("xAI withheld an image that did not respect its moderation rules")
        data = base64.b64decode(response.base64.split(",", 1)[-1])
        images.append(GeneratedImage(data=data, media_type=image_media_type(data)))
    first = final.generated[0] if final.generated else None
    return Response(
        images=tuple(images),
        model=first.model if first is not None and first.model else model,
        raw=final,
        stop_reason="completed",
        provider_cost=_valid_cost(first.cost_usd) if first is not None else None,
    )


def _extract_usage(usage: usage_pb2.SamplingUsage) -> Usage:
    """The toolkit's usage; the gRPC API counts the answer and the reasoning apart, and both are
    billed as output."""
    cache_read = usage.cached_prompt_text_tokens
    return Usage(
        input_tokens=_uncached_input_tokens(usage.prompt_tokens, cache_read),
        output_tokens=usage.completion_tokens + usage.reasoning_tokens,
        cache_read_tokens=cache_read,
    )


def _provider_cost(response: xai_chat.Response) -> float | None:
    """The cost xAI reports for the request, when it reports a valid one."""
    return _valid_cost(response.cost_usd)


_STOPPED = ("REASON_MAX_LEN", "REASON_MAX_CONTEXT", "REASON_TIME_LIMIT")


def _valid_cost(cost: float | None) -> float | None:
    if cost is not None and (cost < 0 or not math.isfinite(cost)):
        logger.warning("Ignoring invalid xAI provider-reported cost: %r", cost)
        return None
    return cost


def _parse_sdk_response(
    response: xai_chat.Response,
    model: str,
    *,
    output_schema: OutputSchema | None = None,
) -> Response:
    """The ``Response`` for the SDK's response (the base adds usage and cost)."""
    text = response.content
    reasoning = response.reasoning_content
    # An answer that a limit stopped may end inside its last call.
    stopped = response.finish_reason in _STOPPED
    last = len(response.tool_calls) - 1
    return Response(
        text=text.strip(),
        tool_calls=tuple(
            ToolCall(
                id=call.id,
                name=call.function.name,
                input=parse_tool_args(call.function.arguments, cut=stopped and place == last),
            )
            for place, call in enumerate(response.tool_calls)
        ),
        thinking=(ThinkingBlock(text=reasoning),) if reasoning else (),
        parsed=parse_structured(text, output_schema) if output_schema and text else None,
        provider_cost=_provider_cost(response),
        stop_reason=response.finish_reason,
        model=response.proto.model or model,
        raw=response,
        response_id=response.id,
    )


def _chunk_events(chunk: xai_chat.Chunk, calls: CallPieces) -> list[StreamEvent]:
    """The text and reasoning deltas of one streamed chunk, and its tool calls, each as one piece
    with the whole input: xAI streams a function call "in whole in a single chunk"
    (https://docs.x.ai/docs/guides/function-calling), which the SDK's accumulator appends whole.
    """
    events: list[StreamEvent] = []
    for call in chunk.tool_calls:
        events.append(
            calls.start(
                len(calls),
                call_id=call.id,
                name=call.function.name,
                input_json=call.function.arguments,
            )
        )
    if chunk.reasoning_content:
        events.append(
            StreamEvent(
                kind="thinking", thinking=ThinkingBlock(text=chunk.reasoning_content), partial=True
            )
        )
    if chunk.content:
        events.append(StreamEvent(kind="text", text=chunk.content))
    return events


class _OfflineChat(ChatClient):
    """The SDK's ``chat.create`` on no channel: it builds and checks a request that belongs to no
    client, and so to no event loop (G-17). ``XAIProvider._bound`` copies the request into one of
    the client, in the loop of the call."""

    def __init__(self) -> None:  # the SDK's own opens a stub on a channel
        pass

    def _make_chat(self, conversation_id: str | None, **settings: Any) -> Chat:
        return Chat(cast("Any", None), conversation_id, **settings)


_OFFLINE_CHAT = _OfflineChat()


# ---------------------------------------------------------------------------
# Provider
# ---------------------------------------------------------------------------


class XAIProvider(LoopAwareClientCache, BaseProvider[_Call, _Final]):
    """xAI provider via the official ``xai-sdk`` (gRPC)."""

    def __init__(
        self,
        model: str,
        api_key: str,
        *,
        timeout: float | None = None,
    ) -> None:
        self._model = model
        self._install_client(
            lambda: xai_sdk.AsyncClient(
                api_key=api_key, channel_options=_CHANNEL_OPTIONS, timeout=timeout
            )
        )

    def _profile(self) -> _Profile:
        return _profile_of(self._model)

    @classmethod
    def model_facts(cls, model: str) -> AdapterFacts:
        """An image model only draws (``prepare`` refuses it). A chat model reasons unasked when
        its profile says it reasons; the multi-agent model takes no client tools, and its effort
        picks the agents. No server tool and no document reaches xAI from this adapter."""
        if family(model, _IMAGE_FAMILIES):
            return DRAWS_ONLY
        profile = _profile_of(model)
        agents = profile.multi_agent
        return AdapterFacts(
            tools=not agents,
            tool_choice_modes=frozenset() if agents else EVERY_TOOL_CHOICE,
            structured_output=True,
            json_mode=True,
            streaming=True,
            thinking_mode="always" if profile.reasons else "none",
            thinking_efforts=ordered_efforts(_AGENTS if agents else profile.efforts),
            thinking_budget=False,
            server_tools=frozenset(),  # until C05 sends them
            input_modalities=frozenset({"text", "image"}),  # documents are dropped
        )

    # ------------------------------------------------------------------
    # The contract
    # ------------------------------------------------------------------

    def prepare(self, request: Request) -> Prepared[Chat]:
        if family(self._model, _IMAGE_FAMILIES):
            raise RequestError(f"{self._model} is an image model: call generate_image()")
        profile = self._profile()
        # A reasoning model refuses ``stop``. Under its other name it was written for another
        # provider's model (this one is its fallback): it is ignored with a warning.
        only_theirs = profile.reasons and "stop" not in request.kwargs
        forwarded = _FORWARDED - {"stop"} if only_theirs else _FORWARDED
        options = parse_options(request.kwargs, forwarded, "xAI")
        messages, message_system = _messages_to_sdk(request.messages)
        system = merge_system_prompts(request.system, message_system)
        params: _Create = {
            "model": self._model,
            "messages": [xai_chat.system(system), *messages] if system else messages,
        }
        params.update(cast("_Create", options.params))
        if options.thinking_budget:
            warnings.warn(
                "thinking_budget is not supported by xAI (only thinking_effort), ignoring",
                stacklevel=4,
            )
        if profile.multi_agent:
            self._agents(params, options)
        else:
            self._reasoning(params, options, profile)
        self._tools(params, request.tools, options, profile)
        if options.output_schema is not None:
            params["response_format"] = _build_response_format(options.output_schema)
        if options.json_mode:
            params["response_format"] = chat_pb2.ResponseFormat(
                format_type=chat_pb2.FormatType.FORMAT_TYPE_JSON_OBJECT
            )
        return Prepared(self._create(params), output_schema=options.output_schema)

    def image_token_bound(self, image: ImageRequest) -> int | None:
        """Grok Imagine bills per image, no image tokens (https://docs.x.ai/developers/pricing)."""
        return 0 if family(self._model, _IMAGE_FAMILIES) else None

    def prepare_image(self, request: Request) -> _ImageCall:
        """An image generation with ``image.sample``; the input images edit."""
        if not family(self._model, _IMAGE_FAMILIES):
            raise RequestError(
                f"{self._model} is not an image model; generate_image takes one such as "
                "grok-imagine-image-2.0"
            )
        return _sample(self._model, request)

    def _reasoning(self, params: _Create, options: Options, profile: _Profile) -> None:
        """``thinking_effort`` applies on its own, since these models reason unasked (as the
        Muse Spark, D13); ``thinking`` asks nothing more, except of a model that does not reason.
        """
        if options.thinking and not profile.reasons:
            raise RequestError(f"{self._model} does not reason: thinking is not available")
        if profile.reasons and (refused := [p for p in _NOT_WHILE_REASONING if p in params]):
            raise RequestError(
                f"{self._model} reasons, and xAI's reasoning models refuse {', '.join(refused)}"
            )
        effort = options.thinking_effort
        if effort is None:
            return
        if effort not in profile.efforts:
            takes = f"thinking_effort in {sorted(profile.efforts)}" if profile.efforts else None
            raise RequestError(
                f"{self._model} takes {takes or 'no thinking_effort'}, not {effort!r}"
            )
        params["reasoning_effort"] = cast("ReasoningEffort", effort)

    def _agents(self, params: _Create, options: Options) -> None:
        """The multi-agent model: the effort picks the number of agents, and ``max_tokens`` is
        not taken (the ``LLM`` always sends one)."""
        params.pop("max_tokens", None)
        effort = options.thinking_effort or ("low" if options.thinking else None)
        if effort is None:
            return
        if effort not in _AGENTS:
            raise RequestError(
                f"{self._model} takes thinking_effort in {sorted(_AGENTS)}, not {effort!r}"
            )
        params.setdefault("agent_count", _AGENTS[effort])

    def _tools(
        self,
        params: _Create,
        tools: list[dict[str, Any]] | None,
        options: Options,
        profile: _Profile,
    ) -> None:
        tools = tools or []
        # The SDK has server-side tools (xai_sdk.tools: web_search, x_search, code_execution…);
        # the toolkit sends them to xAI only once C05 adds them.
        if server := [tool["type"] for tool in tools if tool.get("_server_tool")]:
            raise RequestError(
                f"this adapter sends no xAI server tool yet ({', '.join(server)}): "
                "only function tools reach xAI"
            )
        if tools and profile.multi_agent:
            raise RequestError(f"{self._model} takes no client-side tools")
        if tools:
            params["tools"] = [_tool_to_sdk(tool) for tool in tools]
        if options.tool_choice is not None:
            params["tool_choice"] = _tool_choice(options.tool_choice)

    def _create(self, params: _Create) -> Chat:
        """The SDK's request: ``chat.create`` builds it locally, with no RPC and no client, so
        ``prepare()`` stays pure (a sync stream prepares in its caller's thread)."""
        try:
            return _OFFLINE_CHAT.create(**params)
        except (TypeError, ValueError) as refused:  # the SDK's own validation
            raise RequestError(f"the xAI SDK refused the request: {refused}") from refused

    def _bound(self, chat: Chat) -> Chat:
        """``chat`` as a request of the client, which is built here, in the call's loop, on
        first use (G-17)."""
        client: ChatClient = self._client.chat
        bound = client.create(model=chat.proto.model)
        bound.proto.CopyFrom(chat.proto)
        return bound

    def output_token_bound(self, prepared: _Call) -> int | None:
        """``max_tokens``; the multi-agent model takes none (:meth:`_agents`)."""
        if isinstance(prepared, _ImageCall):
            return None
        proto = prepared.params.proto
        return proto.max_tokens if proto.HasField("max_tokens") else None

    async def send(self, prepared: _Call) -> _Final:
        if isinstance(prepared, _ImageCall):
            return await self._sample_images(prepared)
        chat = self._bound(prepared.params)
        mark_dispatched()  # every local step ran: the request leaves now
        return await chat.sample()

    async def _sample_images(self, call: _ImageCall) -> _Images:
        images = self._client.image  # built here, in the call's loop (G-17)
        mark_dispatched()
        if call.n == 1:
            return _Images((await images.sample(**call.params),))
        found: Sequence[ImageResponse] = await images.sample_batch(n=call.n, **call.params)
        return _Images(tuple(found))

    async def open_stream(self, prepared: _Call) -> AsyncIterator[StreamEvent | Done[_Final]]:
        if isinstance(prepared, _ImageCall):
            raise RequestError("an image generation is not streamed: use generate_image()")
        chat = self._bound(prepared.params)
        mark_dispatched()
        # The SDK pairs every chunk with the response accumulated so far.
        final: xai_chat.Response | None = None
        calls = CallPieces()
        async for accumulated, chunk in chat.stream():
            final = accumulated
            for event in _chunk_events(chunk, calls):
                yield event
        if final is not None:
            yield Done(final)

    def assemble(self, final: _Final, prepared: _Call) -> Response:
        if isinstance(final, _Images):
            return _images_response(final, self._model)
        schema = prepared.output_schema if isinstance(prepared, Prepared) else None
        return _parse_sdk_response(final, self._model, output_schema=schema)

    def usage(self, final: _Final) -> Usage | None:
        if isinstance(final, _Images):
            # A batch's images share one answer and its usage.
            count = len(final.generated)
            first = final.generated[0] if count else None
            if first is None or not first.usage.ListFields():
                return Usage(image_count=count)
            return dataclasses.replace(_extract_usage(first.usage), image_count=count)
        # The stream accumulator copies every chunk's usage, so a stream without one ends with an
        # empty usage: only a usage with a field set was reported.
        return _extract_usage(final.usage) if final.usage.ListFields() else None

    def map_error(self, exc: Exception, *, sent: bool) -> ProviderError | None:
        """The one place that knows gRPC's errors.

        xAI bills requests that break its usage guidelines (https://docs.x.ai/developers/pricing)
        and documents nothing else about failed requests, so only ``RESOURCE_EXHAUSTED`` (a 429,
        D20) is unbilled. ``UNAVAILABLE`` also covers a connection that was never made: gRPC does
        not say whether the request left, so it stays indeterminate.
        """
        if not isinstance(exc, grpc.aio.AioRpcError):
            return refused_or_unread(exc, sent=sent)
        code = exc.code()
        details = exc.details() or code.name
        if code == grpc.StatusCode.RESOURCE_EXHAUSTED:
            return RateLimitError(429, details)
        if code == grpc.StatusCode.UNAVAILABLE:
            return TransportError(details)
        if code == grpc.StatusCode.DEADLINE_EXCEEDED:
            return ProviderTimeout(details)
        return APIError(_HTTP_STATUS.get(code, 500), details)
