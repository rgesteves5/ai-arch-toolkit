"""A stream of an OpenAI-compatible server that ends before its answer does is an error.

The real SDK reads each body. A server may leave out the finish reason or the closing ``[DONE]``;
an answer with neither, nor the usage sent after its last piece, was cut.
"""

from __future__ import annotations

import gzip
import json
from collections.abc import AsyncIterator, Sequence
from typing import Any

import httpx2
import openai
import pytest

from ai_arch_toolkit import LLM, Response
from ai_arch_toolkit.core._exceptions import ResponseError
from ai_arch_toolkit.core._retry import RetryConfig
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
    assert set(body.closed) == {"reading", "body"}


def test_the_sync_form_says_so_too():
    with pytest.raises(ResponseError, match=CUT), _llm([TEXT]).stream_sync("hi") as stream:
        list(stream)
