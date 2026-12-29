"""A stream that ends before its answer does is an error.

The real SDK reads each body. An OpenAI-compatible server may leave out the finish reason or the
closing ``[DONE]``; an answer with neither, nor the usage sent after its last piece, was cut. So
was one of Claude with neither its stop reason nor an event of the end.
"""

from __future__ import annotations

import gzip
import json
from collections.abc import AsyncIterator, Sequence
from typing import Any

import anthropic
import httpx2
import openai
import pytest

from ai_arch_toolkit import LLM, Response
from ai_arch_toolkit.core._exceptions import ResponseError
from ai_arch_toolkit.core._providers._openai_compatible import _Body
from ai_arch_toolkit.core._retry import RetryConfig
from ai_arch_toolkit.toolkit.budget import BudgetExceeded, BudgetPolicy, budget_scope
from tests.fake_provider import Reply, fake_llm

DONE = b"data: [DONE]\n\n"
CUT = "the stream ended without a final message"


def _chunk(delta: dict[str, Any] | None = None, finish: str | None = None, **more: Any) -> bytes:
    choices = [] if delta is None else [{"index": 0, "delta": delta, "finish_reason": finish}]
    chunk = {"id": "c", "object": "chat.completion.chunk", "created": 0, "model": "qwen3:8b"}
    return b"data: " + json.dumps({**chunk, "choices": choices, **more}).encode() + b"\n\n"


TEXT = _chunk({"role": "assistant", "content": "the answer"})
STOP = _chunk({}, "stop")
USAGE = _chunk(usage={"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5})
CALL = _chunk(
    {
        "tool_calls": [
            {
                "index": 0,
                "id": "c1",
                "type": "function",
                "function": {"name": "delete", "arguments": '{"path": "/a'},
            }
        ]
    }
)


class _Pieces(httpx2.AsyncByteStream):
    """A body that comes in ``pieces`` and then ends, as when a server closes the connection."""

    def __init__(self, pieces: Sequence[bytes]) -> None:
        self._pieces = pieces
        self.closed: list[str] = []

    async def __aiter__(self) -> AsyncIterator[bytes]:
        try:
            for piece in self._pieces:
                yield piece
        finally:
            self.closed.append("reading")

    async def aclose(self) -> None:
        self.closed.append("body")


def _llm(
    *bodies: Sequence[bytes] | _Pieces, headers: dict[str, str] | None = None, **options: Any
) -> LLM:
    """A model on a local server that answers with each of ``bodies`` in turn."""
    left = list(bodies)

    def answer(request: httpx2.Request) -> httpx2.Response:
        sent = {"content-type": "text/event-stream", **(headers or {})}
        body = left.pop(0)
        stream = body if isinstance(body, _Pieces) else _Pieces(body)
        return httpx2.Response(200, headers=sent, stream=stream)

    url = "http://localhost:11434/v1"
    llm = LLM("qwen3:8b", base_url=url, **options)
    transport = httpx2.MockTransport(answer)
    llm._provider._client = openai.AsyncOpenAI(  # type: ignore[attr-defined]
        api_key="k",
        base_url=url,
        max_retries=0,
        http_client=httpx2.AsyncClient(transport=transport),
    )
    return llm


async def _read(llm: LLM) -> tuple[str, Response]:
    """The text as it came, and the final answer."""
    async with llm.stream("hi") as stream:
        text = "".join([piece async for piece in stream])
    return text, stream.response


@pytest.mark.parametrize(
    "body",
    [
        [TEXT, STOP, DONE],
        [TEXT, STOP, USAGE, DONE],
        [TEXT, STOP],
        [TEXT, DONE],
        [TEXT, USAGE],
        [_chunk({"reasoning_content": "hm"}), TEXT, USAGE],
        [TEXT, b"data:[DONE]\n\n"],
        [TEXT, b"data: [DO", b"NE]\n\n"],
        [TEXT, b"data: [DONE]"],
        [TEXT + DONE],
        [TEXT.replace(b"\n", b"\r"), b"data: [DONE]\r\r"],
        [TEXT.replace(b"\n", b"\r\n"), b"data: [DONE]\r\n\r\n"],
        [bytes([byte]) for byte in TEXT + DONE],
    ],
)
async def test_one_sign_of_the_end_is_enough(body):
    text, response = await _read(_llm(body))
    assert text == response.text == "the answer"


@pytest.mark.parametrize(
    "body",
    [
        [TEXT],
        [_chunk({"content": "the answer"}, "")],
        [_chunk({"content": "the answer"}, usage={"completion_tokens": 2})],
    ],
)
async def test_a_cut_answer_is_an_error_after_its_text(body):
    came = []
    with pytest.raises(ResponseError, match=CUT) as caught:
        async with _llm(body).stream("hi") as stream:
            async for piece in stream:
                came.append(piece)
    assert came == ["the answer"]
    assert caught.value.delivery == "indeterminate"


@pytest.mark.parametrize("said", [{"reasoning_content": "hm"}, {"refusal": "I cannot"}])
async def test_an_answer_without_a_text_is_whole_once_its_tokens_are_counted(said):
    _, response = await _read(_llm([_chunk(said), USAGE]))
    assert response.usage is not None and response.usage.output_tokens == 2
    with pytest.raises(ResponseError, match=CUT):
        await _read(_llm([_chunk(said)]))


async def test_a_text_that_quotes_the_mark_does_not_end_the_answer():
    quoted = _chunk({"content": "send data: [DONE] at the end, and then"})
    for body in ([quoted], [bytes([byte]) for byte in quoted]):
        with pytest.raises(ResponseError, match=CUT):
            await _read(_llm(body))


async def test_a_cut_tool_call_is_not_run():
    with pytest.raises(ResponseError, match=CUT):
        await _read(_llm([CALL]))


@pytest.mark.parametrize("body", [[], [DONE]])
async def test_nothing_at_all_is_an_error_as_before(body):
    with pytest.raises(ResponseError, match=CUT):
        await _read(_llm(body))


async def test_a_compressed_body_cannot_be_judged_and_is_taken():
    headers = {"content-encoding": "gzip"}
    text, _ = await _read(_llm([gzip.compress(TEXT)], headers=headers))
    assert text == "the answer"


@pytest.mark.parametrize("coding", ["identity", "Identity, identity", ""])
async def test_a_body_that_says_it_is_not_compressed_is_judged(coding):
    headers = {"content-encoding": coding}
    with pytest.raises(ResponseError, match=CUT):
        await _read(_llm([TEXT], headers=headers))
    text, _ = await _read(_llm([TEXT, DONE], headers=headers))
    assert text == "the answer"


async def test_a_cut_answer_is_not_asked_again():
    asked = [[_chunk({"role": "assistant"})], [TEXT, DONE]]
    llm = _llm(*asked, retry=RetryConfig(max_retries=1, base_delay=0.001))
    with pytest.raises(ResponseError, match=CUT):
        await _read(llm)


async def test_nothing_is_asked_again_after_a_text_that_was_read():
    backup, provider = fake_llm()
    llm = _llm(
        [TEXT], [TEXT, DONE], retry=RetryConfig(max_retries=1, base_delay=0.001), fallback=backup
    )
    with pytest.raises(ResponseError, match=CUT):
        await _read(llm)
    assert provider.calls == 0


async def test_a_stream_cut_before_its_first_text_goes_to_the_fallback():
    backup, provider = fake_llm(Reply(response=Response(text="from the backup")))
    text, _ = await _read(_llm([_chunk({"role": "assistant"})], fallback=backup))
    assert text == "from the backup" and provider.calls == 1


async def test_a_reader_that_stops_early_closes_the_body():
    body = _Pieces([TEXT, TEXT, STOP, DONE])
    async with _llm(body).stream("hi") as stream:
        async for _ in stream:
            break
    assert "body" in body.closed  # the connection; older SDKs leave their paused reader to Python


async def test_a_reader_closed_early_closes_what_it_reads():
    pieces = _Pieces([TEXT, TEXT, STOP, DONE])
    reader = aiter(_Body(httpx2.Response(200, stream=pieces)))
    assert await anext(reader) == TEXT
    await reader.aclose()
    assert pieces.closed == ["reading"]


def test_the_sync_form_says_so_too():
    with pytest.raises(ResponseError, match=CUT), _llm([TEXT]).stream_sync("hi") as stream:
        list(stream)


def _event(kind: str, **fields: Any) -> bytes:
    return f"event: {kind}\ndata: {json.dumps({'type': kind, **fields})}\n\n".encode()


def _block(block: dict[str, Any], delta: dict[str, Any]) -> bytes:
    start = _event("content_block_start", index=0, content_block=block)
    return start + _event("content_block_delta", index=0, delta=delta)


def _end(stop_reason: str | None) -> bytes:
    delta = {"stop_reason": stop_reason, "stop_sequence": None}
    return _event("message_delta", delta=delta, usage={"output_tokens": 2})


START = _event(
    "message_start",
    message={
        "id": "m",
        "type": "message",
        "role": "assistant",
        "model": "claude-opus-5-6",
        "content": [],
        "stop_reason": None,
        "stop_sequence": None,
        "usage": {"input_tokens": 3, "output_tokens": 1},
    },
)
SAYS = START + _block({"type": "text", "text": ""}, {"type": "text_delta", "text": "the answer"})
CALLS = START + _block(
    {"type": "tool_use", "id": "tc", "name": "delete", "input": {}},
    {"type": "input_json_delta", "partial_json": '{"path": "/a'},
)
BLOCK_STOP = _event("content_block_stop", index=0)
STOPPED = _event("message_stop")


def _claude(body: Sequence[bytes], **options: Any) -> LLM:
    """A Claude model whose every request is answered by ``body``, as a stream."""

    def answer(request: httpx2.Request) -> httpx2.Response:
        assert json.loads(request.content)["stream"]
        headers = {"content-type": "text/event-stream"}
        return httpx2.Response(200, headers=headers, stream=_Pieces(body))

    llm = LLM("claude-opus-5-6", api_key="k", **options)
    llm._provider._client = anthropic.AsyncAnthropic(  # type: ignore[attr-defined]
        api_key="k",
        max_retries=0,
        http_client=anthropic.DefaultAsyncHttpxClient(transport=httpx2.MockTransport(answer)),
    )
    return llm


LONG = {"max_tokens": 64_000}  # the SDK sends such a request only by stream


@pytest.mark.parametrize(
    ("body", "stop_reason"),
    [
        ([SAYS, BLOCK_STOP, _end("end_turn"), STOPPED], "end_turn"),
        ([SAYS, BLOCK_STOP, _end("end_turn")], "end_turn"),
        ([SAYS, BLOCK_STOP, _end("max_tokens")], "max_tokens"),
        ([SAYS, BLOCK_STOP, _end("pause_turn")], "pause_turn"),
        ([SAYS, BLOCK_STOP, _end("refusal")], "refusal"),
        ([SAYS, BLOCK_STOP, _end(None)], ""),
        ([SAYS, BLOCK_STOP, STOPPED], ""),
    ],
)
async def test_one_sign_of_claudes_end_is_enough(body, stop_reason):
    text, response = await _read(_claude(body))
    whole = await _claude(body, **LONG).complete("hi")
    assert text == response.text == whole.text == "the answer"
    assert response.stop_reason == whole.stop_reason == stop_reason


@pytest.mark.parametrize("body", [[START], [SAYS], [SAYS, BLOCK_STOP], [CALLS]])
async def test_a_cut_answer_of_claude_is_an_error(body):
    with pytest.raises(ResponseError, match=CUT) as caught:
        await _read(_claude(body))
    assert caught.value.delivery == "indeterminate"
    with pytest.raises(ResponseError, match=CUT):
        await _claude(body, **LONG).complete("hi")


async def test_a_claude_stream_cut_before_its_first_text_goes_to_the_fallback():
    backup, provider = fake_llm(Reply(response=Response(text="from the backup")))
    text, _ = await _read(_claude([START], fallback=backup))
    assert text == "from the backup" and provider.calls == 1


async def test_a_cut_answer_counts_at_its_worst_case_in_a_budget():
    llm = _claude([SAYS], max_tokens=1_000)
    with budget_scope(BudgetPolicy(max_cost=0.01)) as scope:
        with pytest.raises(ResponseError, match=CUT):
            await _read(llm)
        # $20 per million tokens out: up to 1,000 of them may have been billed.
        assert scope.snapshot().uncertain_cost.to_float() == pytest.approx(0.02, rel=0.02)
        with pytest.raises(BudgetExceeded):
            await _read(llm)
