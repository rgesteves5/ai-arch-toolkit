"""One line of a batch's results that cannot be read is its own error; the others stay."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from anthropic.types.messages import MessageBatchIndividualResponse

from ai_arch_toolkit import LLM

ODD = "one\u2028two\x85three"  # JSON does not escape these, and str.splitlines() cuts at them


def _gpt(custom_id: str, text: str = "ok") -> str:
    part = {"type": "output_text", "text": text, "annotations": []}
    message = {"type": "message", "id": "m", "role": "assistant", "status": "completed"}
    body = {"status": "completed", "output": [{**message, "content": [part]}]}
    entry = {"custom_id": custom_id, "response": {"body": body}}
    return json.dumps(entry, ensure_ascii=False)


async def _read_gpt(*lines: str) -> list[tuple[str, str | None, bool]]:
    client = MagicMock()
    batch = SimpleNamespace(
        errors=None, output_file_id="f", error_file_id=None, endpoint="/v1/responses", status="ok"
    )
    client.batches.retrieve = AsyncMock(return_value=batch)
    client.files.content = AsyncMock(return_value=SimpleNamespace(text="\n".join(lines) + "\n"))
    llm = LLM("gpt-4o", api_key="k")
    llm._provider._client = client
    return _shown(await llm.batch_results("b"))


async def _read_claude(*lines: Any) -> list[tuple[str, str | None, bool]]:
    async def results(batch_id: str) -> Any:
        async def entries() -> Any:
            for line in lines:
                yield (
                    MessageBatchIndividualResponse.model_construct(**line)
                    if isinstance(line, dict)
                    else line
                )

        return entries()

    client = MagicMock()
    client.messages.batches.results = results
    llm = LLM("claude-opus-5-6", api_key="k")
    llm._provider._client = client
    return _shown(await llm.batch_results("b"))


def _claude(custom_id: str, content: Any = None) -> dict[str, Any]:
    message = {
        "id": "m",
        "model": "claude-opus-5-6",
        "role": "assistant",
        "stop_reason": "end_turn",
        "content": [{"type": "text", "text": "ok"}] if content is None else content,
        "usage": {"input_tokens": 1, "output_tokens": 1},
    }
    return {"custom_id": custom_id, "result": {"type": "succeeded", "message": message}}


def _shown(results: list[Any]) -> list[tuple[str, str | None, bool]]:
    return [(r.custom_id, r.response and r.response.text, bool(r.error)) for r in results]


@pytest.mark.parametrize(
    ("bad", "custom_id"),
    [(_gpt("x")[:40], ""), ("[1]", ""), ('{"custom_id": "x", "response": "oops"}', "x")],
)
async def test_openai_keeps_the_good_lines(bad, custom_id):
    read = await _read_gpt(_gpt("a"), bad, _gpt("b"))
    assert read == [("a", "ok", False), (custom_id, None, True), ("b", "ok", False)]


async def test_a_line_separator_inside_an_answer_does_not_end_its_line():
    assert await _read_gpt(_gpt("a", ODD), _gpt("b") + "\r") == [
        ("a", ODD, False),
        ("b", "ok", False),
    ]


@pytest.mark.parametrize(
    ("bad", "custom_id"),
    [(_claude("x", content=5), "x"), ({"custom_id": "x", "result": None}, "x"), ([1], "")],
)
async def test_anthropic_keeps_the_good_lines(bad, custom_id):
    read = await _read_claude(_claude("a"), bad, _claude("b"))
    assert read == [("a", "ok", False), (custom_id, None, True), ("b", "ok", False)]


@pytest.mark.parametrize(
    ("status", "errors", "said"),
    [
        ("in_progress", None, "batch b has no results: its status is in_progress"),
        ("failed", SimpleNamespace(data=["line 1 is bad"]), "batch b was refused: "),
    ],
)
async def test_a_batch_without_results_says_why_in_the_log(status, errors, said, caplog):
    batch = SimpleNamespace(
        errors=errors, output_file_id=None, error_file_id=None, endpoint="/v1/responses"
    )
    batch.status = status
    llm = LLM("gpt-4o", api_key="k")
    llm._provider._client = client = MagicMock()
    client.batches.retrieve = AsyncMock(return_value=batch)
    assert await llm.batch_results("b") == []
    [record] = caplog.records
    assert record.message.startswith(said)
