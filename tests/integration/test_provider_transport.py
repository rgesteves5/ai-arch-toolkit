"""Transport failures through each adapter and its real SDK, against a loopback server only.

Each case must leave as the right typed error with the right delivery, the fact the meter's
disposition (R01) and the retry and fallback rules read.
"""

from __future__ import annotations

import base64
import json
import re
from dataclasses import dataclass
from typing import Any

import grpc
import pytest
from google import genai

from ai_arch_toolkit.core import image, tool_result
from ai_arch_toolkit.core._exceptions import (
    APIError,
    Delivery,
    ProviderError,
    ProviderTimeout,
    RateLimitError,
    RequestError,
    ResponseError,
    TransportError,
)
from ai_arch_toolkit.core._providers._anthropic import AnthropicProvider
from ai_arch_toolkit.core._providers._gemini import GeminiProvider, _http_options
from ai_arch_toolkit.core._providers._meta import MetaProvider
from ai_arch_toolkit.core._providers._openai import OpenAIProvider
from ai_arch_toolkit.core._providers._openai_compatible import OpenAICompatibleProvider
from tests.integration import fakegrpc, fakeserver
from tests.provider_calls import complete, generate_image, stream

pytestmark = pytest.mark.integration

HI = [{"role": "user", "content": "hi"}]


@dataclass(frozen=True, slots=True)
class Outcome:
    error: type[ProviderError] | None
    delivery: Delivery | None = None


def _openai_chunk(**delta: Any) -> dict[str, Any]:
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "gpt-4o",
        "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
    }


OPENAI_ERROR = {"error": {"message": "busy", "type": "server_error", "code": None}}
OPENAI_OK = {
    "id": "chatcmpl-1",
    "object": "chat.completion",
    "created": 0,
    "model": "gpt-4o",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "ok"},
            "finish_reason": "stop",
        }
    ],
    "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
}
OPENAI_EVENTS = [
    fakeserver.sse(_openai_chunk(role="assistant", content="o")),
    fakeserver.sse(_openai_chunk(content="k")),
]


def _openai(port: int, timeout: float = 2.0) -> OpenAICompatibleProvider:
    """An OpenAI-compatible server on another host: Chat Completions (D43)."""
    return OpenAICompatibleProvider(
        "gpt-4o", "local-test", base_url=f"http://127.0.0.1:{port}/v1", timeout=timeout
    )


async def _outcome(call: Any) -> Outcome:
    try:
        await call
    except ProviderError as error:
        return Outcome(type(error), error.delivery)
    return Outcome(None)


# A case: how the server behaves, and what complete() and a stream must raise.
CASES: dict[str, tuple[dict[str, Any], Outcome, Outcome]] = {
    "429": (
        {"behaviour": "status", "status": 429, "body": OPENAI_ERROR},
        Outcome(RateLimitError, "unbilled"),
        Outcome(RateLimitError, "unbilled"),
    ),
    "500": (
        {"behaviour": "status", "status": 500, "body": OPENAI_ERROR},
        Outcome(APIError, "indeterminate"),
        Outcome(APIError, "indeterminate"),
    ),
    "529": (
        {"behaviour": "status", "status": 529, "body": OPENAI_ERROR},
        Outcome(APIError, "indeterminate"),
        Outcome(APIError, "indeterminate"),
    ),
    "closed without an answer": (
        {"behaviour": "close"},
        Outcome(TransportError, "indeterminate"),
        Outcome(TransportError, "indeterminate"),
    ),
    "reset": (
        {"behaviour": "reset"},
        Outcome(TransportError, "indeterminate"),
        Outcome(TransportError, "indeterminate"),
    ),
    "silent": (
        {"behaviour": "hang", "seconds": 1.0},
        Outcome(ProviderTimeout, "indeterminate"),
        Outcome(ProviderTimeout, "indeterminate"),
    ),
    "200 that is not JSON": (
        {"behaviour": "raw", "raw": b"<html>not json</html>"},
        Outcome(ResponseError, "indeterminate"),
        Outcome(ResponseError, "indeterminate"),  # no event: the stream never finishes
    ),
    "error inside the stream": (
        {
            "behaviour": "sse",
            "events": [*OPENAI_EVENTS, fakeserver.sse(OPENAI_ERROR)],
        },
        Outcome(None),
        Outcome(ResponseError, "indeterminate"),
    ),
    "cut mid-stream": (
        {"behaviour": "sse", "events": OPENAI_EVENTS, "ending": "drop"},
        Outcome(None),
        Outcome(TransportError, "indeterminate"),
    ),
    "success": (
        {"behaviour": "sse", "events": [*OPENAI_EVENTS, fakeserver.sse("[DONE]")]},
        Outcome(None),
        Outcome(None),
    ),
}


@pytest.mark.parametrize("case", CASES)
async def test_openai_transport_failures_are_typed_with_their_delivery(case: str) -> None:
    behaviour, on_complete, on_stream = CASES[case]
    kwargs = dict(behaviour)
    server, port, _ = await fakeserver.start(kwargs.pop("behaviour"), **kwargs)
    async with server:
        provider = _openai(port, timeout=0.3 if case == "silent" else 2.0)
        if case not in ("error inside the stream", "cut mid-stream", "success"):
            assert await _outcome(complete(provider, HI)) == on_complete
        assert await _outcome(stream(provider, HI)) == on_stream
        await provider.close()


async def test_openai_a_refused_connection_was_never_sent() -> None:
    provider = _openai(fakeserver.closed_port())
    assert await _outcome(complete(provider, HI)) == Outcome(TransportError, "not_sent")
    assert await _outcome(stream(provider, HI)) == Outcome(TransportError, "not_sent")
    await provider.close()


@pytest.mark.wire_contract(tolerate=[r"^OpenAICompatibleProvider: stop\."])  # the set
async def test_openai_a_request_the_sdk_cannot_serialize_was_never_sent() -> None:
    # The SDK serializes the body before handing it to the transport: a set is not JSON.
    server, port, stats = await fakeserver.start("status", body=OPENAI_OK)
    async with server:
        provider = _openai(port)
        outcome = await _outcome(complete(provider, HI, stop={"never"}))
        await provider.close()
    assert outcome == Outcome(RequestError, "not_sent")
    assert stats.requests == 0


async def test_openai_success_through_the_real_sdk() -> None:
    server, port, _ = await fakeserver.start("status", body=OPENAI_OK)
    async with server:
        provider = _openai(port)
        response = await complete(provider, HI)
        await provider.close()
    assert response.text == "ok"
    assert response.usage.input_tokens == 3


# ---------------------------------------------------------------------------
# xAI: gRPC through the real xai-sdk, against a loopback gRPC server (or a TCP server that does not
# speak it). gRPC has no HTTP status: UNAVAILABLE is a transport failure, DEADLINE_EXCEEDED a
# timeout, and neither says whether the request left, so both stay indeterminate.
# ---------------------------------------------------------------------------

UNBILLED_429 = Outcome(RateLimitError, "unbilled")
API_ERROR = Outcome(APIError, "indeterminate")
TRANSPORT = Outcome(TransportError, "indeterminate")
TIMEOUT = Outcome(ProviderTimeout, "indeterminate")

# A case: the server's script, and what complete() and a stream must raise.
XAI_CASES: dict[str, tuple[fakegrpc.Script, Outcome, Outcome]] = {
    "429": (fakegrpc.Script(code=grpc.StatusCode.RESOURCE_EXHAUSTED), UNBILLED_429, UNBILLED_429),
    "500": (fakegrpc.Script(code=grpc.StatusCode.INTERNAL), API_ERROR, API_ERROR),
    "unavailable": (fakegrpc.Script(code=grpc.StatusCode.UNAVAILABLE), TRANSPORT, TRANSPORT),
    "silent": (fakegrpc.Script(hang=5.0), TIMEOUT, TIMEOUT),
    "error inside the stream": (
        fakegrpc.Script(code=grpc.StatusCode.INTERNAL, abort_after=1),
        API_ERROR,
        API_ERROR,
    ),
    "cut mid-stream": (fakegrpc.Script(drop=True, abort_after=1), Outcome(None), TRANSPORT),
    "success": (fakegrpc.Script(), Outcome(None), Outcome(None)),
}


@pytest.mark.parametrize("case", XAI_CASES)
async def test_xai_transport_failures_are_typed_with_their_delivery(case: str) -> None:
    script, on_complete, on_stream = XAI_CASES[case]
    async with fakegrpc.serving(script) as (_, port):
        provider = await fakegrpc.provider(
            "grok-4.6", port, timeout=0.3 if case == "silent" else 2.0
        )
        assert await _outcome(complete(provider, HI)) == on_complete
        assert await _outcome(stream(provider, HI)) == on_stream
        await provider.close()


@pytest.mark.parametrize("behaviour", ["close", "reset"])
async def test_xai_a_server_that_drops_the_connection_is_a_transport_failure(
    behaviour: fakeserver.Behaviour,
) -> None:
    server, port, _ = await fakeserver.start(behaviour)
    async with server:
        provider = await fakegrpc.provider("grok-4.6", port)
        assert await _outcome(complete(provider, HI)) == TRANSPORT
        assert await _outcome(stream(provider, HI)) == TRANSPORT
        await provider.close()


async def test_xai_a_refused_connection_stays_indeterminate() -> None:
    # gRPC reports it as UNAVAILABLE, as it does a failure after the request left.
    provider = await fakegrpc.provider("grok-4.6", fakeserver.closed_port())
    assert await _outcome(complete(provider, HI)) == TRANSPORT
    assert await _outcome(stream(provider, HI)) == TRANSPORT
    await provider.close()


async def test_xai_a_request_the_sdk_refuses_is_never_sent() -> None:
    # The SDK's chat.create checks the proto field types while the adapter prepares the request.
    async with fakegrpc.serving() as (script, port):
        provider = await fakegrpc.provider("grok-4.6", port)
        outcome = await _outcome(complete(provider, HI, temperature="hot"))
        await provider.close()
    assert outcome == Outcome(RequestError, "not_sent")
    assert script.requests == []


# ---------------------------------------------------------------------------
# Gemini: the real google-genai SDK over its httpx2 stack, against the loopback HTTP server.
# ---------------------------------------------------------------------------

GEMINI_ERROR = {"error": {"code": 500, "message": "busy", "status": "INTERNAL"}}
GEMINI_OK = {
    "candidates": [
        {"content": {"role": "model", "parts": [{"text": "ok"}]}, "finishReason": "STOP"}
    ],
    "usageMetadata": {"promptTokenCount": 3, "candidatesTokenCount": 1, "totalTokenCount": 4},
    "modelVersion": "gemini-3.8-flash",
    "responseId": "resp-1",
}
GEMINI_EVENTS = [
    fakeserver.sse({"candidates": [{"content": {"role": "model", "parts": [{"text": "o"}]}}]}),
    fakeserver.sse({"candidates": [{"content": {"role": "model", "parts": [{"text": "k"}]}}]}),
]


async def _gemini(port: int, timeout: float = 2.0) -> GeminiProvider:
    """The adapter, with its own HTTP options pointed at 127.0.0.1."""
    provider = GeminiProvider("gemini-3.8-flash", "local-test", timeout=timeout)
    await provider.close()  # its client for Google never connected
    options = _http_options("gemini-3.8-flash", timeout).model_copy(
        update={"base_url": f"http://127.0.0.1:{port}"}
    )
    provider._install_client(lambda: genai.Client(api_key="local-test", http_options=options))
    return provider


def _gemini_status(status: int) -> dict[str, Any]:
    body = {"error": {"code": status, "message": "scripted", "status": "X"}}
    return {"behaviour": "status", "status": status, "body": body}


UNBILLED = Outcome(APIError, "unbilled")

# A case: how the server behaves, and what complete() and a stream must raise.
GEMINI_CASES: dict[str, tuple[dict[str, Any], Outcome, Outcome]] = {
    "429": (_gemini_status(429), UNBILLED_429, UNBILLED_429),
    "400": (_gemini_status(400), UNBILLED, UNBILLED),
    "500": (_gemini_status(500), UNBILLED, UNBILLED),
    "503": (_gemini_status(503), API_ERROR, API_ERROR),
    "closed without an answer": ({"behaviour": "close"}, TRANSPORT, TRANSPORT),
    "reset": ({"behaviour": "reset"}, TRANSPORT, TRANSPORT),
    "silent": ({"behaviour": "hang", "seconds": 1.0}, TIMEOUT, TIMEOUT),
    "200 that is not JSON": (
        {"behaviour": "raw", "raw": b"<html>not json</html>"},
        Outcome(ResponseError, "indeterminate"),
        Outcome(ResponseError, "indeterminate"),
    ),
    "error inside the stream": (
        {"behaviour": "sse", "events": [*GEMINI_EVENTS, fakeserver.sse(GEMINI_ERROR)]},
        Outcome(None),
        API_ERROR,  # tokens may already be billed: not the 500 of the billing page
    ),
    "cut mid-stream": (
        {"behaviour": "sse", "events": GEMINI_EVENTS, "ending": "drop"},
        Outcome(None),
        TRANSPORT,
    ),
    "success": ({"behaviour": "sse", "events": GEMINI_EVENTS}, Outcome(None), Outcome(None)),
}
STREAM_ONLY = ("error inside the stream", "cut mid-stream", "success")


@pytest.mark.parametrize("case", GEMINI_CASES)
async def test_gemini_transport_failures_are_typed_with_their_delivery(case: str) -> None:
    behaviour, on_complete, on_stream = GEMINI_CASES[case]
    kwargs = dict(behaviour)
    server, port, _ = await fakeserver.start(kwargs.pop("behaviour"), **kwargs)
    async with server:
        provider = await _gemini(port, timeout=0.3 if case == "silent" else 2.0)
        if case not in STREAM_ONLY:
            assert await _outcome(complete(provider, HI)) == on_complete
        assert await _outcome(stream(provider, HI)) == on_stream
        await provider.close()


async def test_gemini_a_dropped_connection_is_sent_once() -> None:
    # The SDK's aiohttp path re-sent it after a pause of 1 to 10 s, outside any retry option.
    server, port, stats = await fakeserver.start("close")
    async with server:
        provider = await _gemini(port)
        assert await _outcome(complete(provider, HI)) == TRANSPORT
        await provider.close()
    assert stats.requests == 1


async def test_gemini_a_refused_connection_was_never_sent() -> None:
    provider = await _gemini(fakeserver.closed_port())
    assert await _outcome(complete(provider, HI)) == Outcome(TransportError, "not_sent")
    assert await _outcome(stream(provider, HI)) == Outcome(TransportError, "not_sent")
    await provider.close()


@pytest.mark.wire_contract(tolerate=[r"^GeminiProvider: ValueError \| contents are required\.$"])
async def test_gemini_a_request_the_sdk_refuses_was_never_sent() -> None:
    # The SDK checks the contents before handing the request to the transport.
    server, port, stats = await fakeserver.start("status", body=GEMINI_OK)
    async with server:
        provider = await _gemini(port)
        outcome = await _outcome(complete(provider, []))
        await provider.close()
    assert outcome == Outcome(RequestError, "not_sent")
    assert stats.requests == 0


async def test_gemini_success_through_the_real_sdk() -> None:
    server, port, stats = await fakeserver.start("status", body=GEMINI_OK)
    async with server:
        provider = await _gemini(port)
        response = await complete(provider, HI, thinking_effort="low")
        await provider.close()
    assert response.text == "ok"
    assert response.usage.input_tokens == 3
    sent = json.loads(stats.bodies[0])
    # The SDK passes the thinking config with its proto field names, which proto3 JSON accepts.
    assert sent["generationConfig"]["thinkingConfig"] == {"thinking_level": "LOW"}
    # API version v1, set in code: google-genai 3 reads GOOGLE_GENAI_API_VERSION otherwise.
    assert stats.heads[0].path == "/v1/models/gemini-3.8-flash:generateContent"


@pytest.mark.parametrize(
    ("model", "version"),
    [
        ("gemini-4-carbon", "v1"),
        ("gemini-3.1-pro-preview", "v1beta"),
        ("gemini-2.5-flash-lite", "v1beta"),  # it thinks only there (live, 2026-12-22)
    ],
)
async def test_gemini_calls_each_model_on_the_api_version_that_serves_it(
    model: str, version: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GOOGLE_GENAI_API_VERSION", "v1alpha")  # never read
    server, port, stats = await fakeserver.start("status", body=GEMINI_OK)
    async with server:
        options = _http_options(model, 2.0).model_copy(
            update={"base_url": f"http://127.0.0.1:{port}"}
        )
        provider = GeminiProvider(model, "local-test")
        await provider.close()
        provider._install_client(lambda: genai.Client(api_key="local-test", http_options=options))
        await complete(provider, HI)
        await provider.close()
    assert stats.heads[0].path == f"/{version}/models/{model}:generateContent"


# ---------------------------------------------------------------------------
# Meta: the real openai SDK's Responses API, against the loopback HTTP server.
# ---------------------------------------------------------------------------

META_USAGE = {
    "input_tokens": 30,
    "input_tokens_details": {"cached_tokens": 0},
    "output_tokens": 12,
    "output_tokens_details": {"reasoning_tokens": 5},
    "total_tokens": 42,
}
META_OK = {
    "id": "resp_1",
    "object": "response",
    "created_at": 0,
    "model": "muse-spark-1.3",
    "status": "completed",
    "output": [
        {
            "id": "m1",
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": "ok", "annotations": []}],
        }
    ],
    "parallel_tool_calls": True,
    "tool_choice": "auto",
    "tools": [],
    "usage": META_USAGE,
}
META_FAILED = {
    **META_OK,
    "status": "failed",
    "output": [],
    "error": {"code": "service_overloaded", "message": "busy"},
}
META_ERROR = {"error": {"message": "busy", "type": "server_error", "code": None}}


def _meta_event(kind: str, **fields: Any) -> bytes:
    return fakeserver.sse({"type": kind, "sequence_number": 0, **fields}, event=kind)


def _meta_delta(text: str) -> bytes:
    return _meta_event(
        "response.output_text.delta",
        item_id="m1",
        output_index=0,
        content_index=0,
        delta=text,
        logprobs=[],
    )


META_DELTAS = [_meta_delta("o"), _meta_delta("k")]
META_DONE = _meta_event("response.completed", response=META_OK)


def _meta(port: int, timeout: float = 2.0) -> MetaProvider:
    return MetaProvider(
        "muse-spark-1.3", "local-test", base_url=f"http://127.0.0.1:{port}/v1", timeout=timeout
    )


# A case: how the server behaves, and what complete() and a stream must raise.
META_CASES: dict[str, tuple[dict[str, Any], Outcome, Outcome]] = {
    "429": (
        {"behaviour": "status", "status": 429, "body": META_ERROR},
        UNBILLED_429,
        UNBILLED_429,
    ),
    "500": ({"behaviour": "status", "status": 500, "body": META_ERROR}, API_ERROR, API_ERROR),
    "503": ({"behaviour": "status", "status": 503, "body": META_ERROR}, API_ERROR, API_ERROR),
    "closed without an answer": ({"behaviour": "close"}, TRANSPORT, TRANSPORT),
    "reset": ({"behaviour": "reset"}, TRANSPORT, TRANSPORT),
    "silent": ({"behaviour": "hang", "seconds": 1.0}, TIMEOUT, TIMEOUT),
    "200 that is not JSON": (
        {"behaviour": "raw", "raw": b"<html>not json</html>"},
        Outcome(ResponseError, "indeterminate"),
        Outcome(ResponseError, "indeterminate"),  # no event: the stream never finishes
    ),
    "response.failed inside the stream": (
        {
            "behaviour": "sse",
            "events": [*META_DELTAS, _meta_event("response.failed", response=META_FAILED)],
        },
        Outcome(None),
        API_ERROR,  # service_overloaded is a 503 in Meta's table
    ),
    "error event without a code": (
        {
            "behaviour": "sse",
            "events": [*META_DELTAS, _meta_event("error", code=None, message="x", param=None)],
        },
        Outcome(None),
        Outcome(ResponseError, "indeterminate"),  # a 400 and a 500 share the null code
    ),
    "error payload inside the stream": (
        {
            "behaviour": "sse",
            "events": [
                *META_DELTAS,
                fakeserver.sse({"error": {"code": "service_overloaded", "message": "x"}}),
            ],
        },
        Outcome(None),
        API_ERROR,
    ),
    "cut mid-stream": (
        {"behaviour": "sse", "events": META_DELTAS, "ending": "drop"},
        Outcome(None),
        TRANSPORT,
    ),
    "success": (
        {"behaviour": "sse", "events": [*META_DELTAS, META_DONE]},
        Outcome(None),
        Outcome(None),
    ),
}
META_STREAM_ONLY = (
    "response.failed inside the stream",
    "error event without a code",
    "error payload inside the stream",
    "cut mid-stream",
    "success",
)


@pytest.mark.parametrize("case", META_CASES)
async def test_meta_transport_failures_are_typed_with_their_delivery(case: str) -> None:
    behaviour, on_complete, on_stream = META_CASES[case]
    kwargs = dict(behaviour)
    server, port, _ = await fakeserver.start(kwargs.pop("behaviour"), **kwargs)
    async with server:
        provider = _meta(port, timeout=0.3 if case == "silent" else 2.0)
        if case not in META_STREAM_ONLY:
            assert await _outcome(complete(provider, HI)) == on_complete
        assert await _outcome(stream(provider, HI)) == on_stream
        await provider.close()


async def test_meta_a_failed_response_keeps_the_usage_it_reported() -> None:
    server, port, _ = await fakeserver.start("status", body=META_FAILED)
    async with server:
        provider = _meta(port)
        with pytest.raises(APIError) as failed:
            await complete(provider, HI)
        await provider.close()
    assert (failed.value.status_code, failed.value.delivery) == (503, "indeterminate")
    assert failed.value.usage is not None and failed.value.usage.output_tokens == 12


async def test_meta_a_refused_connection_was_never_sent() -> None:
    provider = _meta(fakeserver.closed_port())
    assert await _outcome(complete(provider, HI)) == Outcome(TransportError, "not_sent")
    assert await _outcome(stream(provider, HI)) == Outcome(TransportError, "not_sent")
    await provider.close()


@pytest.mark.wire_contract(tolerate=[r"^MetaProvider: prompt_cache_key \| "])  # the set
async def test_meta_a_request_the_sdk_cannot_serialize_was_never_sent() -> None:
    server, port, stats = await fakeserver.start("status", body=META_OK)
    async with server:
        provider = _meta(port)
        outcome = await _outcome(complete(provider, HI, prompt_cache_key={"not", "json"}))
        await provider.close()
    assert outcome == Outcome(RequestError, "not_sent")
    assert stats.requests == 0


async def test_meta_success_through_the_real_sdk() -> None:
    server, port, stats = await fakeserver.start("status", body=META_OK)
    async with server:
        provider = _meta(port)
        response = await complete(provider, HI, thinking_effort="low")
        await provider.close()
    assert response.text == "ok"
    assert response.usage.input_tokens == 30
    sent = json.loads(stats.bodies[0])
    assert (sent["store"], sent["reasoning"]) == (False, {"effort": "low"})


# ---------------------------------------------------------------------------
# OpenAI's own host: the real openai SDK's Responses API (D43), against the loopback HTTP server.
# The adapter is built by hand with a loopback base_url; create_provider would send that host to
# the OpenAI-compatible adapter.
# ---------------------------------------------------------------------------

RESPONSES_OK = {**META_OK, "model": "gpt-6-luna"}
RESPONSES_FAILED = {
    **RESPONSES_OK,
    "status": "failed",
    "output": [],
    "error": {"code": "server_error", "message": "busy"},
}
RESPONSES_DONE = _meta_event("response.completed", response=RESPONSES_OK)


@pytest.mark.parametrize(
    ("model", "inputs", "names"),
    [
        ("muse-image-1.0", 1, [b"image"]),
        # The SDK's own name for a list, image[], answers 400 (live, 2026-12-22).
        ("muse-image-2.0", 2, [b"image[0]", b"image[1]"]),
    ],
)
async def test_meta_input_images_go_by_the_names_it_takes(
    model: str, inputs: int, names: list[bytes]
) -> None:
    png = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32
    answer = {"created": 1, "data": [{"b64_json": base64.b64encode(png).decode()}]}
    server, port, stats = await fakeserver.start("status", body=answer)
    async with server:
        provider = MetaProvider(model, "local-test", base_url=f"http://127.0.0.1:{port}/v1")
        response = await generate_image(provider, "merge them", *[image(png)] * inputs)
        await provider.close()
    assert response.images[0].data == png
    assert response.usage.image_count == 1
    assert (stats.heads[0].method, stats.heads[0].path) == ("POST", "/v1/images/edits")
    assert re.findall(rb' name="(image[^"]*)"', stats.bodies[0]) == names
    assert model.encode() in stats.bodies[0] and b"merge them" in stats.bodies[0]


def _openai_responses(
    port: int, timeout: float = 2.0, model: str = "gpt-6-luna"
) -> OpenAIProvider:
    return OpenAIProvider(
        model, "local-test", base_url=f"http://127.0.0.1:{port}/v1", timeout=timeout
    )


# A case: how the server behaves, and what complete() and a stream must raise. The failures
# inside a response carry OpenAI's codes: server_error is a 500 in its table.
OPENAI_RESPONSES_CASES: dict[str, tuple[dict[str, Any], Outcome, Outcome]] = {
    "429": (
        {"behaviour": "status", "status": 429, "body": OPENAI_ERROR},
        UNBILLED_429,
        UNBILLED_429,
    ),
    "500": ({"behaviour": "status", "status": 500, "body": OPENAI_ERROR}, API_ERROR, API_ERROR),
    "closed without an answer": ({"behaviour": "close"}, TRANSPORT, TRANSPORT),
    "silent": ({"behaviour": "hang", "seconds": 1.0}, TIMEOUT, TIMEOUT),
    "response.failed inside the stream": (
        {
            "behaviour": "sse",
            "events": [*META_DELTAS, _meta_event("response.failed", response=RESPONSES_FAILED)],
        },
        Outcome(None),
        API_ERROR,
    ),
    "error payload inside the stream": (
        {
            "behaviour": "sse",
            "events": [
                *META_DELTAS,
                fakeserver.sse({"error": {"code": "server_error", "message": "x"}}),
            ],
        },
        Outcome(None),
        API_ERROR,
    ),
    "cut mid-stream": (
        {"behaviour": "sse", "events": META_DELTAS, "ending": "drop"},
        Outcome(None),
        TRANSPORT,
    ),
    "success": (
        {"behaviour": "sse", "events": [*META_DELTAS, RESPONSES_DONE]},
        Outcome(None),
        Outcome(None),
    ),
}


@pytest.mark.parametrize("case", OPENAI_RESPONSES_CASES)
async def test_openai_responses_failures_are_typed_with_their_delivery(case: str) -> None:
    behaviour, on_complete, on_stream = OPENAI_RESPONSES_CASES[case]
    kwargs = dict(behaviour)
    server, port, _ = await fakeserver.start(kwargs.pop("behaviour"), **kwargs)
    async with server:
        provider = _openai_responses(port, timeout=0.3 if case == "silent" else 2.0)
        if behaviour["behaviour"] != "sse":
            assert await _outcome(complete(provider, HI)) == on_complete
        assert await _outcome(stream(provider, HI)) == on_stream
        await provider.close()


async def test_openai_responses_a_failed_response_keeps_the_usage_it_reported() -> None:
    server, port, _ = await fakeserver.start("status", body=RESPONSES_FAILED)
    async with server:
        provider = _openai_responses(port)
        with pytest.raises(APIError) as failed:
            await complete(provider, HI)
        await provider.close()
    assert (failed.value.status_code, failed.value.delivery) == (500, "indeterminate")
    assert failed.value.usage is not None and failed.value.usage.output_tokens == 12


async def test_openai_responses_a_refused_connection_was_never_sent() -> None:
    provider = _openai_responses(fakeserver.closed_port())
    assert await _outcome(complete(provider, HI)) == Outcome(TransportError, "not_sent")
    await provider.close()


@pytest.mark.wire_contract(tolerate=[r"^OpenAIProvider: top_logprobs \| "])  # the set
async def test_openai_responses_a_request_the_sdk_cannot_serialize_was_never_sent() -> None:
    server, port, stats = await fakeserver.start("status", body=RESPONSES_OK)
    async with server:
        provider = _openai_responses(port, model="gpt-4o")
        outcome = await _outcome(complete(provider, HI, top_logprobs={"not", "json"}))
        await provider.close()
    assert outcome == Outcome(RequestError, "not_sent")
    assert stats.requests == 0


WEATHER_TOOL = {
    "name": "get_weather",
    "description": "Return the current weather for a city.",
    "input_schema": {
        "type": "object",
        "properties": {"city": {"type": "string"}, "unit": {"type": "string"}},
        "required": ["city"],
    },
}
REASONED_CALL = {
    **RESPONSES_OK,
    "id": "resp_turn",
    "output": [
        {
            "id": "rs_1",
            "type": "reasoning",
            "summary": [{"type": "summary_text", "text": "Look the weather up."}],
            "encrypted_content": "enc-rs_1",
        },
        {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "phase": "commentary",
            "content": [{"type": "output_text", "text": "Checking.", "annotations": []}],
        },
        {
            "id": "fc_1",
            "type": "function_call",
            "call_id": "call_1",
            "name": "get_weather",
            "arguments": '{"city": "Lisbon"}',
            "status": "completed",
        },
    ],
}
REASONED_EVENTS = [
    _meta_event(
        "response.reasoning_summary_text.delta",
        item_id="rs_1",
        output_index=0,
        summary_index=0,
        delta="Look the weather up.",
    ),
    _meta_event(
        "response.output_text.delta",
        item_id="msg_1",
        output_index=1,
        content_index=0,
        delta="Checking.",
        logprobs=[],
    ),
    _meta_event("response.completed", response=REASONED_CALL),
]


@pytest.mark.parametrize("streamed", [False, True])
async def test_openai_a_tool_loop_replays_its_encrypted_reasoning(streamed: bool) -> None:
    first = (
        fakeserver.Reply(events=REASONED_EVENTS) if streamed else fakeserver.Reply(REASONED_CALL)
    )
    server, port, stats = await fakeserver.start(
        "script", replies=[first, fakeserver.Reply(RESPONSES_OK)]
    )
    question = {"role": "user", "content": "Weather in Lisbon?"}
    options = {"tools": [WEATHER_TOOL], "thinking": True, "thinking_effort": "low"}
    async with server:
        provider = _openai_responses(port)
        if streamed:
            _, turn = await stream(provider, [question], **options)
        else:
            turn = await complete(provider, [question], **options)
        result = tool_result("Sunny, 24C", tool_use_id="call_1", name="get_weather")
        final = await complete(provider, [question, turn.to_message(), result], **options)
        await provider.close()

    assert [block.text for block in turn.thinking] == ["Look the weather up."]
    assert final.text == "ok"
    sent = [json.loads(body) for body in stats.bodies]
    assert sent[0]["store"] is False and "include" not in sent[0]
    assert sent[0]["reasoning"] == {"effort": "low", "summary": "auto"}
    assert sent[0]["tools"][0]["strict"] is False
    replayed = sent[1]["input"]
    assert [item.get("type", "message") for item in replayed] == [
        "message",
        "reasoning",
        "message",
        "function_call",
        "function_call_output",
    ]
    assert replayed[1]["encrypted_content"] == "enc-rs_1"
    assert replayed[2]["phase"] == "commentary"
    assert replayed[4] == {
        "type": "function_call_output",
        "call_id": "call_1",
        "output": "Sunny, 24C",
    }


# ---------------------------------------------------------------------------
# Anthropic: the real anthropic SDK against the loopback HTTP server. Failed requests are not
# charged, a client timeout is (https://support.claude.com/en/articles/8977456).
# ---------------------------------------------------------------------------

CLAUDE_USAGE = {"input_tokens": 3, "output_tokens": 1}
CLAUDE_OK = {
    "id": "msg_1",
    "type": "message",
    "role": "assistant",
    "model": "claude-opus-5",
    "content": [{"type": "text", "text": "ok"}],
    "stop_reason": "end_turn",
    "stop_sequence": None,
    "usage": CLAUDE_USAGE,
}


def _claude_event(kind: str, **fields: Any) -> bytes:
    return fakeserver.sse({"type": kind, **fields}, event=kind)


def _claude_error(status: int, kind: str) -> dict[str, Any]:
    body = {"type": "error", "error": {"type": kind, "message": "scripted"}}
    return {"behaviour": "status", "status": status, "body": body}


CLAUDE_START = [
    _claude_event("message_start", message={**CLAUDE_OK, "content": [], "stop_reason": None}),
    _claude_event("content_block_start", index=0, content_block={"type": "text", "text": ""}),
    _claude_event("content_block_delta", index=0, delta={"type": "text_delta", "text": "o"}),
    _claude_event("content_block_delta", index=0, delta={"type": "text_delta", "text": "k"}),
]
CLAUDE_END = [
    _claude_event("content_block_stop", index=0),
    _claude_event(
        "message_delta",
        delta={"stop_reason": "end_turn", "stop_sequence": None},
        usage={"output_tokens": 2},
    ),
    _claude_event("message_stop"),
]
CLAUDE_BAD_TOOL = [
    _claude_event("message_start", message={**CLAUDE_OK, "content": [], "stop_reason": None}),
    _claude_event(
        "content_block_start",
        index=0,
        content_block={"type": "tool_use", "id": "tc_1", "name": "fn", "input": {}},
    ),
    _claude_event(
        "content_block_delta", index=0, delta={"type": "input_json_delta", "partial_json": "{no"}
    ),
    _claude_event("content_block_stop", index=0),
]


def _claude(port: int, timeout: float | None = 2.0) -> AnthropicProvider:
    return AnthropicProvider(
        "claude-opus-5", "local-test", base_url=f"http://127.0.0.1:{port}", timeout=timeout
    )


# A case: how the server behaves, and what complete() and a stream must raise.
CLAUDE_CASES: dict[str, tuple[dict[str, Any], Outcome, Outcome]] = {
    "429": (_claude_error(429, "rate_limit_error"), UNBILLED_429, UNBILLED_429),
    "400": (_claude_error(400, "invalid_request_error"), UNBILLED, UNBILLED),
    "500": (_claude_error(500, "api_error"), UNBILLED, UNBILLED),
    "529": (_claude_error(529, "overloaded_error"), UNBILLED, UNBILLED),
    "closed without an answer": ({"behaviour": "close"}, TRANSPORT, TRANSPORT),
    "reset": ({"behaviour": "reset"}, TRANSPORT, TRANSPORT),
    "silent": ({"behaviour": "hang", "seconds": 1.0}, TIMEOUT, TIMEOUT),
    "200 that is not JSON": (
        {"behaviour": "raw", "raw": b"<html>not json</html>"},
        Outcome(ResponseError, "indeterminate"),
        Outcome(ResponseError, "indeterminate"),
    ),
    "error inside the stream": (
        {
            "behaviour": "sse",
            "events": [
                *CLAUDE_START,
                fakeserver.sse(
                    {"type": "error", "error": {"type": "overloaded_error", "message": "busy"}},
                    event="error",
                ),
            ],
        },
        Outcome(None),
        API_ERROR,  # overloaded_error is a 529; after a 200, tokens may already be billed
    ),
    "malformed tool input in the stream": (
        {"behaviour": "sse", "events": CLAUDE_BAD_TOOL},
        Outcome(None),
        Outcome(ResponseError, "indeterminate"),
    ),
    "cut mid-stream": (
        {"behaviour": "sse", "events": CLAUDE_START, "ending": "drop"},
        Outcome(None),
        TRANSPORT,
    ),
    "success": (
        {"behaviour": "sse", "events": [*CLAUDE_START, *CLAUDE_END]},
        Outcome(None),
        Outcome(None),
    ),
}
CLAUDE_STREAM_ONLY = (
    "error inside the stream",
    "malformed tool input in the stream",
    "cut mid-stream",
    "success",
)


@pytest.mark.parametrize("case", CLAUDE_CASES)
async def test_claude_transport_failures_are_typed_with_their_delivery(case: str) -> None:
    behaviour, on_complete, on_stream = CLAUDE_CASES[case]
    kwargs = dict(behaviour)
    server, port, _ = await fakeserver.start(kwargs.pop("behaviour"), **kwargs)
    async with server:
        provider = _claude(port, timeout=0.3 if case == "silent" else 2.0)
        if case not in CLAUDE_STREAM_ONLY:
            assert await _outcome(complete(provider, HI, max_tokens=64)) == on_complete
        assert await _outcome(stream(provider, HI, max_tokens=64)) == on_stream
        await provider.close()


async def test_claude_a_refused_connection_was_never_sent() -> None:
    provider = _claude(fakeserver.closed_port())
    assert await _outcome(complete(provider, HI, max_tokens=64)) == Outcome(
        TransportError, "not_sent"
    )
    assert await _outcome(stream(provider, HI, max_tokens=64)) == Outcome(
        TransportError, "not_sent"
    )
    await provider.close()


@pytest.mark.parametrize(
    ("model", "options"),
    [
        ("claude-opus-5", {"max_tokens": 128_000}),
        # An older model's thinking budget adds to max_tokens: 16 000 and 8 000 pass the limit.
        ("claude-haiku-4-5", {"max_tokens": 16_000, "thinking": True, "thinking_budget": 8_000}),
    ],
)
async def test_claude_a_request_the_sdk_would_refuse_goes_by_stream(
    model: str, options: dict[str, Any]
) -> None:
    # Without a timeout of its own, the SDK refuses a non-streaming call that may take over
    # 10 minutes, before sending it (G-18): the adapter streams it and returns the whole message.
    server, port, stats = await fakeserver.start("sse", events=[*CLAUDE_START, *CLAUDE_END])
    async with server:
        provider = AnthropicProvider(model, "local-test", base_url=f"http://127.0.0.1:{port}")
        response = await complete(provider, HI, **options)
        await provider.close()
    assert json.loads(stats.bodies[0])["stream"] is True
    assert response.text == "ok"
    assert response.usage.output_tokens == 2


async def test_claude_a_request_within_the_sdk_limit_goes_without_a_stream() -> None:
    server, port, stats = await fakeserver.start("status", body=CLAUDE_OK)
    async with server:
        provider = _claude(port, timeout=None)
        response = await complete(provider, HI, max_tokens=8_000)
        await provider.close()
    assert "stream" not in json.loads(stats.bodies[0])
    assert response.text == "ok"


async def test_claude_a_timeout_of_the_callers_own_keeps_a_long_request_unstreamed() -> None:
    # A timeout the caller sets turns the SDK's refusal off: the request goes as they chose.
    server, port, stats = await fakeserver.start("status", body=CLAUDE_OK)
    async with server:
        provider = _claude(port, timeout=30.0)
        response = await complete(provider, HI, max_tokens=128_000)
        await provider.close()
    assert "stream" not in json.loads(stats.bodies[0])
    assert response.text == "ok"


async def test_claude_success_through_the_real_sdk() -> None:
    server, port, stats = await fakeserver.start("status", body=CLAUDE_OK)
    async with server:
        provider = _claude(port)
        response = await complete(provider, HI, max_tokens=64, thinking=True)
        await provider.close()
    assert response.text == "ok"
    assert response.usage.input_tokens == 3
    sent = json.loads(stats.bodies[0])
    assert sent["thinking"] == {"type": "adaptive", "display": "summarized"}
    # anthropic 2.x: API version 2026-10-21, the key as a bearer token.
    head = stats.heads[0].headers
    assert head["anthropic-version"] == "2026-10-21"
    assert head["authorization"] == "Bearer local-test"
    assert "x-api-key" not in head


async def test_claude_a_request_that_samples_stays_on_api_version_2023_06_01() -> None:
    # 2026-10-21 refuses temperature, top_p and top_k on every model; a model that samples keeps
    # them on 2023-06-01. Thinking drops the temperature, so that request needs no old version.
    server, port, stats = await fakeserver.start("status", body=CLAUDE_OK)
    async with server:
        provider = AnthropicProvider(
            "claude-sonnet-4-6", "local-test", base_url=f"http://127.0.0.1:{port}"
        )
        await complete(provider, HI, max_tokens=64, temperature=0.2)
        await complete(provider, HI, max_tokens=64, temperature=0.2, thinking=True)
        await provider.close()
    sampled, thought = (json.loads(body) for body in stats.bodies)
    assert stats.heads[0].headers["anthropic-version"] == "2023-06-01"
    assert sampled["temperature"] == 0.2
    assert stats.heads[1].headers["anthropic-version"] == "2026-10-21"
    assert "temperature" not in thought
