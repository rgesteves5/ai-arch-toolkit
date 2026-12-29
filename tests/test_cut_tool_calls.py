"""A tool call that the length limit cut is never run with the inputs it lacks.

"After `max_tokens` the input of the last call can be cut off" (the ``anthropic`` SDK's tool
runner). The SDK closes what was written as if it were whole, so ``delete`` with a cut path would
run on its default one. The real SDK reads each answer here. OpenAI's interface sends the text of
the input, where only a call cut before its first letter looks like one without inputs.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import anthropic
import httpx2
import pytest
from anthropic.types import Message
from openai.types.chat import ChatCompletion
from openai.types.responses import Response as SDKResponse
from xai_sdk.proto import sample_pb2

from ai_arch_toolkit import LLM, Agent, ReasoningSpec, Response, ToolGroup, tool, user
from ai_arch_toolkit.core import tool_from_schema
from ai_arch_toolkit.core._providers._openai import OpenAIProvider
from ai_arch_toolkit.core._providers._openai_compatible import OpenAICompatibleProvider
from tests.integration import fakegrpc
from tests.provider_calls import assembled, complete, prepare, stream

LIMITS = ["max_tokens", "model_context_window_exceeded"]
MESSAGE = {
    "id": "m",
    "type": "message",
    "role": "assistant",
    "model": "claude-opus-5-6",
    "content": [],
    "stop_reason": None,
    "stop_sequence": None,
    "usage": {"input_tokens": 3, "output_tokens": 1},
}
THINKING = {"type": "thinking", "thinking": "Clean up.", "signature": "signed"}


def _event(kind: str, **fields: Any) -> str:
    return f"event: {kind}\ndata: {json.dumps({'type': kind, **fields})}\n\n"


def _text(text: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    return {"type": "text", "text": ""}, [{"type": "text_delta", "text": text}]


def _thinking() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    return {**THINKING, "thinking": "", "signature": ""}, [
        {"type": "thinking_delta", "thinking": THINKING["thinking"]},
        {"type": "signature_delta", "signature": THINKING["signature"]},
    ]


def _call(name: str, *written: str, **whole: Any) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """A call whose input comes in pieces of JSON ``written``, or ``whole`` in its first event."""
    block = {"type": "tool_use", "id": f"call_{name}", "name": name, "input": whole}
    return block, [{"type": "input_json_delta", "partial_json": text} for text in written]


def _streamed(stop_reason: str, *blocks: tuple[dict[str, Any], list[dict[str, Any]]]) -> str:
    events = [_event("message_start", message=MESSAGE)]
    for index, (block, deltas) in enumerate(blocks):
        events.append(_event("content_block_start", index=index, content_block=block))
        events += [_event("content_block_delta", index=index, delta=delta) for delta in deltas]
        events.append(_event("content_block_stop", index=index))
    end = {"stop_reason": stop_reason, "stop_sequence": None}
    events.append(_event("message_delta", delta=end, usage={"output_tokens": 9}))
    return "".join([*events, _event("message_stop")])


def _plain(stop_reason: str, *blocks: dict[str, Any]) -> dict[str, Any]:
    return {**MESSAGE, "content": list(blocks), "stop_reason": stop_reason}


def _use(name: str, **input: Any) -> dict[str, Any]:
    return {"type": "tool_use", "id": f"call_{name}", "name": name, "input": input}


def _claude(*answers: str | dict[str, Any], **options: Any) -> tuple[LLM, list[dict[str, Any]]]:
    """A Claude model that gives each of ``answers`` in turn, and the bodies it was sent."""
    left: list[str | dict[str, Any]] = list(answers)
    sent: list[dict[str, Any]] = []

    def answer(request: httpx2.Request) -> httpx2.Response:
        sent.append(json.loads(request.content))
        body = left.pop(0)
        if isinstance(body, dict):
            return httpx2.Response(200, json=body)
        return httpx2.Response(200, headers={"content-type": "text/event-stream"}, text=body)

    llm = LLM("claude-opus-5-6", api_key="k", **options)
    llm._provider._client = anthropic.AsyncAnthropic(  # type: ignore[attr-defined]
        api_key="k",
        max_retries=0,
        http_client=anthropic.DefaultAsyncHttpxClient(transport=httpx2.MockTransport(answer)),
    )
    return llm, sent


def _inputs(response: Response) -> list[tuple[str, dict[str, Any]]]:
    return [(call.name, call.input) for call in response.tool_calls]


async def _both(body: str) -> list[tuple[str, dict[str, Any]]]:
    """The calls of a streamed answer: read as a stream, and as a long ``complete()``."""
    llm, _ = _claude(body)
    async with llm.stream_events("hi") as stream:
        events = [event async for event in stream]
    inputs = _inputs(stream.response)
    finished = [event.tool_call for event in events if event.kind == "tool_call"]
    assert [(call.name, call.input) for call in finished if call] == inputs
    long, sent = _claude(body, max_tokens=64_000)
    assert _inputs(await long.complete("hi")) == inputs
    assert sent[0]["stream"] is True
    return inputs


@pytest.mark.parametrize("limit", LIMITS)
@pytest.mark.parametrize("written", ['{"path": "/a', '{"deep": true, "path": "/a', '{"path"', ""])
async def test_a_call_cut_in_a_stream_keeps_its_text(limit, written):
    body = _streamed(limit, _text("Now "), _call("delete", *([written] if written else [])))
    assert await _both(body) == [("delete", {"_raw": written})]


@pytest.mark.parametrize("reason", ["refusal", "end_turn", "tool_use"])
async def test_a_text_that_is_not_whole_json_is_cut_whatever_stopped_it(reason):
    body = _streamed(reason, _call("delete", '{"path": ', '"/a'))
    assert await _both(body) == [("delete", {"_raw": '{"path": "/a'})]


@pytest.mark.parametrize("written", [[], [""]])
async def test_a_call_without_inputs_at_the_very_end_cannot_be_told_from_a_cut_one(written):
    for stop_reason in (*LIMITS, "refusal"):
        body = _streamed(stop_reason, _call("move", '{"to": "/b"}'), _call("now", *written))
        assert await _both(body) == [("move", {"to": "/b"}), ("now", {"_raw": ""})]


@pytest.mark.parametrize("limit", LIMITS)
async def test_only_the_cut_call_of_several_is_refused(limit):
    body = _streamed(limit, _call("now"), _call("move", '{"to": "/b"}'), _call("delete", '{"pa'))
    assert await _both(body) == [
        ("now", {}),
        ("move", {"to": "/b"}),
        ("delete", {"_raw": '{"pa'}),
    ]


@pytest.mark.parametrize(
    ("stop_reason", "blocks", "inputs"),
    [
        ("max_tokens", [_call("delete", '{"path": ', '"/a"}')], {"path": "/a"}),
        ("max_tokens", [_call("delete", '{"path": "/a"}'), _text("and")], {"path": "/a"}),
        ("max_tokens", [_call("delete"), _text("and")], {}),
        ("max_tokens", [_call("delete", path="/a")], {"path": "/a"}),
        ("refusal", [_call("delete", '{"path": "/a"}')], {"path": "/a"}),
        ("tool_use", [_call("delete")], {}),
        ("tool_use", [_call("delete", "")], {}),
        ("tool_use", [_call("delete", "{}")], {}),
    ],
)
async def test_a_whole_call_of_a_stream_stays_as_it_is(stop_reason, blocks, inputs):
    assert await _both(_streamed(stop_reason, *blocks)) == [("delete", inputs)]


@pytest.mark.parametrize("limit", LIMITS)
@pytest.mark.parametrize("partial", [{}, {"deep": True}])
async def test_the_last_call_of_a_plain_answer_at_the_limit_counts_as_cut(limit, partial):
    # Such an answer holds no text of the input to judge it by.
    llm, _ = _claude(_plain(limit, _use("now"), _use("delete", **partial)))
    expected = [("now", {}), ("delete", {"_raw": json.dumps(partial)})]
    assert _inputs(await llm.complete("hi")) == expected


async def test_a_plain_answer_stopped_by_the_filter_refuses_only_a_call_without_inputs():
    llm, _ = _claude(_plain("refusal", _use("now")), _plain("refusal", _use("delete", path="/a")))
    assert _inputs(await llm.complete("hi")) == [("now", {"_raw": "{}"})]
    assert _inputs(await llm.complete("hi")) == [("delete", {"path": "/a"})]


@pytest.mark.parametrize(
    "answer",
    [
        _plain("tool_use", _use("now"), _use("delete", path="/a")),
        _plain(
            "max_tokens", _use("now"), _use("delete", path="/a"), {"type": "text", "text": "a"}
        ),
        _plain("end_turn", _use("now"), _use("delete", path="/a")),
    ],
)
async def test_a_whole_call_of_a_plain_answer_stays_as_it_is(answer):
    llm, _ = _claude(answer)
    assert _inputs(await llm.complete("hi")) == [("now", {}), ("delete", {"path": "/a"})]


async def test_a_batch_marks_it_too():
    answers = {
        "cut": _plain("max_tokens", _use("delete")),
        "whole": _plain("tool_use", _use("delete")),
    }

    async def entries() -> Any:
        for custom_id, answer in answers.items():
            result = SimpleNamespace(type="succeeded", message=Message.model_validate(answer))
            yield SimpleNamespace(custom_id=custom_id, result=result)

    async def results(_: str) -> Any:
        return entries()

    llm, _ = _claude()
    client = SimpleNamespace(messages=SimpleNamespace(batches=SimpleNamespace(results=results)))
    llm._provider._client = client  # type: ignore[attr-defined]
    cut, whole = await llm.batch_results("b")
    assert cut.response and _inputs(cut.response) == [("delete", {"_raw": "{}"})]
    assert whole.response and _inputs(whole.response) == [("delete", {})]


@pytest.mark.parametrize("streamed", [True, False])
async def test_the_tool_does_not_run_and_the_model_is_told(streamed):
    ran: list[str] = []

    @tool
    def delete(path: str = "/everything") -> str:
        """Delete a folder."""
        ran.append(path)
        return f"deleted {path}"

    cut: str | dict[str, Any] = _plain("max_tokens", THINKING, _use("delete"))
    done: str | dict[str, Any] = _plain("end_turn", {"type": "text", "text": "Done."})
    if streamed:
        cut = _streamed("max_tokens", _thinking(), _call("delete", '{"path": "/a'))
        done = _streamed("end_turn", _text("Done."))
    llm, sent = _claude(cut, done, max_tokens=64_000 if streamed else 1_000)
    run = await Agent(ReasoningSpec(strategy="react"), llm, ToolGroup(delete)).run("Clean up.")
    assert ran == [] and run.text == "Done."
    turn, results = sent[1]["messages"][-2:]
    # The turn goes back as Claude sent it, its thinking signed, with the input that was refused.
    assert [block["type"] for block in turn["content"]] == ["thinking", "tool_use"]
    assert turn["content"][0]["signature"] == "signed"
    assert turn["content"][1]["input"] == {"_raw": '{"path": "/a' if streamed else "{}"}
    [result] = results["content"]
    assert result["is_error"] is True and "_raw" in json.dumps(result["content"])


async def test_no_part_of_a_cut_password_reaches_the_trace():
    @tool
    def login(user: str = "") -> str:
        """Log in."""
        return "done"

    cut = _streamed("max_tokens", _call("login", '{"password": "hunter2 with spaces'))
    llm, _ = _claude(cut, _streamed("end_turn", _text("Done.")), max_tokens=64_000)
    run = await Agent(ReasoningSpec(strategy="react"), llm, ToolGroup(login)).run("Log in.")
    trace = json.dumps(run.flow_result.trace.to_dict(), default=str)
    assert run.text == "Done." and "hunter2" not in trace and "with spaces" not in trace


async def test_a_tool_that_takes_any_name_does_not_run_either():
    ran: list[dict[str, Any]] = []

    def delete(arguments: dict[str, Any]) -> str:
        ran.append(arguments)
        return "deleted"

    schema = {"type": "object", "properties": {"path": {"type": "string"}}}
    act = tool_from_schema(delete, name="delete", description="Delete.", input_schema=schema)
    cut = _streamed("max_tokens", _call("delete", '{"path": "/a'))
    llm, _ = _claude(cut, _streamed("end_turn", _text("Done.")), max_tokens=64_000)
    run = await Agent(ReasoningSpec(strategy="react"), llm, ToolGroup(act)).run("Clean up.")
    assert ran == [] and run.text == "Done."


async def _final_of_a_stream(provider: Any, messages: list[dict[str, Any]]) -> Response:
    return (await stream(provider, messages))[1]


def _chat(finish_reason: str, *inputs: str) -> ChatCompletion:
    calls = [
        {"id": f"c{i}", "type": "function", "function": {"name": "delete", "arguments": text}}
        for i, text in enumerate(inputs)
    ]
    message = {"role": "assistant", "content": None, "tool_calls": calls}
    choice = {"index": 0, "finish_reason": finish_reason, "message": message}
    return ChatCompletion.model_validate(
        {"id": "c", "object": "chat.completion", "created": 0, "model": "q", "choices": [choice]}
    )


@pytest.mark.parametrize(
    ("finish_reason", "inputs", "expected"),
    [
        ("length", ["", ""], [{}, {"_raw": ""}]),
        ("length", ["", '{"pa'], [{}, {"_raw": '{"pa'}]),
        ("length", ['{"path": "/a"}'], [{"path": "/a"}]),
        ("length", ["{}"], [{}]),
        ("content_filter", ["", ""], [{}, {"_raw": ""}]),
        ("content_filter", ['{"path": "/a"}'], [{"path": "/a"}]),
        ("tool_calls", ["", ""], [{}, {}]),
        ("stop", [""], [{}]),
    ],
)
def test_a_call_of_a_compatible_server_cut_before_its_input(finish_reason, inputs, expected):
    provider = OpenAICompatibleProvider("q", "k", base_url="http://localhost:11434/v1")
    response = assembled(provider, _chat(finish_reason, *inputs))
    assert [call.input for call in response.tool_calls] == expected


@pytest.mark.parametrize(
    ("finish", "inputs", "expected"),
    [
        (sample_pb2.REASON_MAX_LEN, ["", ""], [{}, {"_raw": ""}]),
        (sample_pb2.REASON_MAX_CONTEXT, [""], [{"_raw": ""}]),
        (sample_pb2.REASON_TIME_LIMIT, [""], [{"_raw": ""}]),
        (sample_pb2.REASON_MAX_LEN, ['{"path": "/a'], [{"_raw": '{"path": "/a'}]),
        (sample_pb2.REASON_MAX_LEN, ['{"path": "/a"}'], [{"path": "/a"}]),
        (sample_pb2.REASON_TOOL_CALLS, ["", ""], [{}, {}]),
    ],
)
@pytest.mark.parametrize("read", [complete, _final_of_a_stream])
async def test_a_call_of_grok_cut_before_its_input(monkeypatch, read, finish, inputs, expected):
    # With its telemetry on, the SDK itself refuses an input that is not JSON.
    monkeypatch.setenv("XAI_SDK_DISABLE_SENSITIVE_TELEMETRY_ATTRIBUTES", "1")
    calls = [(f"c{i}", "delete", text) for i, text in enumerate(inputs)]
    script = fakegrpc.Script(
        response=fakegrpc.answer("", calls=calls, finish=finish),
        chunks=[fakegrpc.chunk("", calls=calls, finish=finish, usage=fakegrpc.USAGE)],
    )
    async with fakegrpc.serving(script) as (_, port):
        provider = await fakegrpc.provider("grok-4.6", port)
        response = await read(provider, [user("hi")])
        await provider.close()
    assert [call.input for call in response.tool_calls] == expected


def _responses(reason: str, *calls: tuple[str, str]) -> SDKResponse:
    output = [
        {
            "type": "function_call",
            "call_id": f"c{i}",
            "name": "delete",
            "arguments": text,
            "status": status,
        }
        for i, (text, status) in enumerate(calls)
    ]
    fields = {"parallel_tool_calls": True, "tool_choice": "auto", "tools": []}
    return SDKResponse.model_validate(
        {
            "id": "r",
            "created_at": 0,
            "model": "gpt-6-luna",
            "object": "response",
            "status": "incomplete",
            "incomplete_details": {"reason": reason},
            "output": output,
            **fields,
        }
    )


@pytest.mark.parametrize("reason", ["max_output_tokens", "content_filter"])
def test_a_call_of_openai_cut_before_its_input_goes_back_as_it_came(reason):
    provider = OpenAIProvider("gpt-6-luna", "k")
    calls = (("", "completed"), ('{"path": "/a"}', "completed"), ("", "incomplete"))
    final = _responses(reason, *calls)
    response = assembled(provider, final)
    assert [call.input for call in response.tool_calls] == [{}, {"path": "/a"}, {"_raw": ""}]
    replay = prepare(provider, [user("hi"), response.to_message()]).params["input"]
    assert [item["arguments"] for item in replay if item.get("type") == "function_call"] == [
        "",
        '{"path": "/a"}',
        "",
    ]
