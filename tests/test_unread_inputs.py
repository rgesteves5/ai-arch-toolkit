"""A call whose input could not be read never reaches its tool, whatever the tool's schema.

The input arrives as text under ``_raw``. A closed schema refuses that name; a tool that takes any
name, or has one of its own called ``_raw``, would run with the broken text.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import pickle
from collections.abc import Callable
from typing import Any

import pytest
from openai.types.chat import ChatCompletion

from ai_arch_toolkit import Agent, ReasoningSpec, Response, ToolCall, ToolGroup, tool
from ai_arch_toolkit.core import async_execute_tool, execute_tool, tool_from_schema
from ai_arch_toolkit.core._providers._openai_compatible import OpenAICompatibleProvider
from ai_arch_toolkit.core._redaction import redact
from tests.fake_provider import Reply, fake_llm
from tests.provider_calls import assembled

UNREAD = ['{"path": "/a', "delete it", "[1, 2]", "5"]
PATH = {"type": "string"}


def _called(name: str, arguments: str) -> ToolCall:
    """The call as the adapter reads it from a server that sent ``arguments``."""
    call = {"id": "c", "type": "function", "function": {"name": name, "arguments": arguments}}
    message = {"role": "assistant", "content": None, "tool_calls": [call]}
    choice = {"index": 0, "finish_reason": "tool_calls", "message": message}
    final = ChatCompletion.model_validate(
        {"id": "c", "object": "chat.completion", "created": 0, "model": "q", "choices": [choice]}
    )
    provider = OpenAICompatibleProvider("q", "k", base_url="http://localhost:11434/v1")
    [read] = assembled(provider, final).tool_calls
    return read


def _any_name(ran: list[Any]) -> Callable[..., Any]:
    @tool
    def act(**anything: Any) -> str:
        """Act."""
        ran.append(anything)
        return "done"

    return act


def _own_raw(ran: list[Any]) -> Callable[..., Any]:
    @tool
    def act(_raw: str = "") -> str:
        """Act."""
        ran.append({"_raw": _raw})
        return "done"

    return act


def _plain_function(ran: list[Any]) -> Callable[..., Any]:
    def act(**anything: Any) -> str:
        """Act."""
        ran.append(anything)
        return "done"

    return act


def _from_schema(schema: dict[str, Any]) -> Callable[[list[Any]], Callable[..., Any]]:
    def make(ran: list[Any]) -> Callable[..., Any]:
        def act(arguments: dict[str, Any]) -> str:
            ran.append(arguments)
            return "done"

        return tool_from_schema(act, name="act", description="Act.", input_schema=schema)

    return make


OPEN = [
    _any_name,
    _plain_function,
    _own_raw,
    _from_schema({"type": "object", "properties": {"path": PATH}}),
    _from_schema({"type": "object", "properties": {"path": PATH}, "additionalProperties": True}),
    _from_schema({"type": "object", "properties": {"_raw": PATH}, "required": ["_raw"]}),
    _from_schema({"type": "object"}),
]


@pytest.mark.parametrize("make", OPEN)
@pytest.mark.parametrize("sent", UNREAD)
async def test_no_tool_runs_with_an_input_that_could_not_be_read(make, sent):
    ran: list[Any] = []
    act, call = make(ran), _called("act", sent)
    assert call.input == {"_raw": sent}
    for result in (
        execute_tool(call, [act]),
        await async_execute_tool(call, [act]),
        ToolGroup(act).execute(call),
        await ToolGroup(act).async_execute(call),
    ):
        assert result.error is not None and result.error.type == "validation_error"
        assert result.error.message.startswith("Tool 'act' got unexpected argument(s) '_raw'; ")
        assert result.error.details["argument"] == "_raw"
    assert ran == []


@pytest.mark.parametrize("make", OPEN)
def test_a_raw_of_the_models_own_is_an_argument_like_any_other(make):
    ran: list[Any] = []
    result = ToolGroup(make(ran)).execute(_called("act", '{"_raw": "a text"}'))
    assert result.ok and ran == [{"_raw": "a text"}]


def test_a_closed_tool_answers_as_before():
    @tool
    def delete(path: str = "/everything") -> str:
        """Delete."""
        raise AssertionError("ran")

    @tool
    def move(source: str, target: str) -> str:
        """Move."""
        raise AssertionError("ran")

    @tool
    def now() -> str:
        """The time."""
        raise AssertionError("ran")

    group = ToolGroup(delete, move, now)
    said = {
        "delete": "Tool 'delete' got unexpected argument(s) '_raw'; expected: path",
        "move": "Tool 'move' is missing required argument(s) 'source', 'target'",
        "now": "Tool 'now' got unexpected argument(s) '_raw'; expected: none",
    }
    for name, message in said.items():
        result = group.execute(_called(name, '{"path": "/a'))
        assert result.error is not None and result.error.message == message


async def test_nobody_is_asked_to_approve_it():
    ran: list[Any] = []

    @tool(requires_approval=True)
    def act(**anything: Any) -> str:
        """Act."""
        ran.append(anything)
        return "done"

    async def approve(request: Any) -> Any:
        raise AssertionError("asked")

    result = await ToolGroup(act, approval_handler=approve).async_execute(_called("act", "{"))
    assert result.error is not None and result.error.type == "validation_error" and ran == []


@pytest.mark.parametrize(
    "travel",
    [
        lambda call: dataclasses.replace(call, id="other"),
        copy.copy,
        copy.deepcopy,
        lambda call: dataclasses.replace(call, input=call.input.copy()),
        lambda call: ToolCall(**dataclasses.asdict(call)),
        lambda call: ToolCall(**Response(tool_calls=(call,)).to_message()["tool_calls"][0]),
        lambda call: pickle.loads(pickle.dumps(call)),
    ],
)
def test_a_copy_of_the_call_is_refused_too(travel):
    ran: list[Any] = []
    assert not ToolGroup(_any_name(ran)).execute(travel(_called("act", "{"))).ok
    assert ran == []


async def test_the_model_is_told_and_goes_on():
    ran: list[Any] = []
    call = _called("act", '{"path": "/a')
    answers = (Response(tool_calls=(call,)), Response(text="Done."))
    llm, provider = fake_llm(*(Reply(response=answer) for answer in answers))
    run = await Agent(ReasoningSpec(strategy="react"), llm, ToolGroup(_any_name(ran))).run("Act.")
    assert ran == [] and run.text == "Done." and provider.calls == 2


@pytest.mark.parametrize("make", [dict, lambda read: json.loads(json.dumps(read))])
def test_a_plain_dict_of_it_loses_the_mark(make):
    # The type is the mark. A closed tool still refuses the name; one that takes any name runs.
    ran: list[Any] = []
    call = _called("act", "{")
    assert ToolGroup(_any_name(ran)).execute(dataclasses.replace(call, input=make(call.input))).ok
    assert ran == [{"_raw": "{"}]


SECRETS = [
    '{"password": "hunter2 with spaces',
    '{"cookie": "hunter2 with spaces',
    '{"credentials": {"user": "hunter2", "pin": "with spaces',
    '{"passwords": ["hunter2", "with spaces',
    '{"password": "a\\"hunter2 with spaces',
    "hunter2 with spaces",
]


@pytest.mark.parametrize("sent", SECRETS)
async def test_the_text_that_could_not_be_read_stays_out_of_the_trace(sent):
    # Nobody knows which part of it is a secret: it cannot be read by its keys.
    call = _called("act", sent)
    assert call.input["_raw"] == sent and "hunter2" not in f"{call} {call.input!r}"
    answers = (Response(tool_calls=(call,), raw=call), Response(text="Done."))
    llm, _ = fake_llm(*(Reply(response=answer) for answer in answers))
    run = await Agent(ReasoningSpec(strategy="react"), llm, ToolGroup(_any_name([]))).run("Act.")
    trace = run.flow_result.trace
    written = json.dumps(trace.to_dict(), default=str)
    assert "hunter2" not in written and "with spaces" not in written
    first = trace.to_dict(trace_mode="full_debug")["steps"][0]
    assert first["output_result"]["value"].tool_calls[0].input == {"_raw": sent}


@pytest.mark.parametrize("sent", SECRETS)
def test_nor_in_the_answer_of_the_provider_that_is_kept_beside_it(sent):
    call = {"id": "c", "type": "function", "function": {"name": "act", "arguments": sent}}
    message = {"role": "assistant", "content": None, "tool_calls": [call]}
    choice = {"index": 0, "finish_reason": "length", "message": message}
    raw = ChatCompletion.model_validate(
        {"id": "c", "object": "chat.completion", "created": 0, "model": "q", "choices": [choice]}
    )
    answer = Response(tool_calls=(_called("act", sent),), raw=raw)
    written = str(redact({"answer": answer, "messages": [answer.to_message()]}))
    assert "hunter2" not in written and "with spaces" not in written
