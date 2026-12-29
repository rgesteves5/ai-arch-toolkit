"""A batch's request takes what a call takes."""

from __future__ import annotations

import dataclasses
import json
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import BaseModel

from ai_arch_toolkit import LLM, BatchRequest, RequestError, ToolGroup, cache, image, tool, user
from ai_arch_toolkit.core import web_search
from tests.fake_provider import fake_llm

PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 20


class City(BaseModel):
    name: str


@tool
def weather(city: str) -> str:
    """The weather of a city.

    Args:
        city: Its name.
    """
    return city


def _llm(model: str) -> tuple[LLM, MagicMock]:
    llm = LLM(model, api_key="k")
    client = MagicMock()
    client.messages.batches.create = AsyncMock(return_value=SimpleNamespace(id="b1"))
    client.files.create = AsyncMock(return_value=SimpleNamespace(id="f1"))
    client.batches.create = AsyncMock(return_value=SimpleNamespace(id="b1"))
    client.messages.create = AsyncMock(side_effect=RuntimeError("only the request matters"))
    client.responses.create = AsyncMock(side_effect=RuntimeError("only the request matters"))
    llm._provider._client = client
    return llm, client


def _batch_body(client: MagicMock) -> dict[str, Any]:
    if client.messages.batches.create.called:
        [line] = client.messages.batches.create.call_args.kwargs["requests"]
        return line["params"]
    return json.loads(client.files.create.call_args.kwargs["file"].read())["body"]


def _call_body(client: MagicMock) -> dict[str, Any]:
    create = client.messages.create if client.messages.create.called else client.responses.create
    return dict(create.call_args.kwargs)


CASES: list[tuple[Any, Any, dict[str, Any]]] = [
    ("hi", None, {}),
    ([user(["see", image(PNG)])], None, {}),
    ([user([cache("long")])], None, {}),
    ("hi", [weather], {}),
    ("hi", weather, {}),
    ("hi", ToolGroup(weather), {}),
    ("hi", [web_search()], {}),
    ("hi", None, {"output_schema": City}),
]


@pytest.mark.parametrize("model", ["claude-opus-5-6", "gpt-6-luna"])
@pytest.mark.parametrize("case", range(len(CASES)))
async def test_a_line_is_the_request_a_call_sends(model, case):
    messages, tools, kwargs = CASES[case]
    llm, client = _llm(model)
    request = BatchRequest(messages=messages, tools=tools, custom_id="a", kwargs=kwargs)
    assert await llm.batch_submit([request]) == "b1"
    with pytest.raises(Exception, match="only the request matters"):
        await llm.complete(messages, tools=tools, **kwargs)
    assert json.loads(json.dumps(_call_body(client))) == json.loads(
        json.dumps(_batch_body(client))
    )


async def test_the_old_recipe_still_sends_plain_text():
    llm, provider = fake_llm()
    request = BatchRequest(messages=[user("hi")], custom_id="a", kwargs={"max_tokens": 9})
    await llm.batch_submit([dataclasses.asdict(request)])
    await llm.batch_submit([request])
    assert provider.batches[0] == provider.batches[1]


async def test_a_line_in_the_adapters_own_form_is_untouched():
    llm, provider = fake_llm()
    line = {
        "messages": [user("hi")],
        "custom_id": "a",
        "tools": [
            {"name": "t", "description": "d", "input_schema": {"type": "object"}},
            {"_server_tool": True, "type": "web_search"},
        ],
    }
    await llm.batch_submit([line])
    assert provider.batches == [[line]]


@pytest.mark.parametrize(
    "tools",
    [
        [weather, None],
        "weather",
        ["weather"],
        {"description": "x"},
        [weather, {"description": "x"}],
        [dataclasses.asdict(web_search())],
    ],
)
@pytest.mark.parametrize("model", ["claude-opus-5-6", "gpt-6-luna"])
async def test_a_tool_that_would_be_left_out_is_refused(model, tools):
    llm, client = _llm(model)
    good = BatchRequest(messages="hi", custom_id="good")
    with pytest.raises(RequestError, match=r"batch request 'bad': .* is not a tool"):
        await llm.batch_submit([good, BatchRequest(messages="hi", tools=tools, custom_id="bad")])
    assert not client.messages.batches.create.called and not client.files.create.called


async def test_a_tool_given_twice_is_sent_once():
    llm, client = _llm("claude-opus-5-6")
    await llm.batch_submit([BatchRequest(messages="hi", tools=[weather, weather], custom_id="a")])
    assert [tool["name"] for tool in _batch_body(client)["tools"]] == ["weather"]


async def test_dicts_go_as_they_came():
    # Claude takes a name that starts with a digit, and a local server may take a dotted one.
    llm, provider = fake_llm()
    tools = [{"name": "3d_search", "input_schema": {}}, {"name": "a.b", "input_schema": {}}]
    line = {"messages": [user("hi")], "tools": tools, "custom_id": "a"}
    await llm.batch_submit([line])
    assert provider.batches == [[line]]


@pytest.mark.parametrize("tools", [None, [], {}, ToolGroup()])
async def test_no_tools_is_no_tools(tools):
    llm, client = _llm("claude-opus-5-6")
    await llm.batch_submit([{"messages": [user("hi")], "tools": tools, "custom_id": "a"}])
    assert "tools" not in _batch_body(client)
