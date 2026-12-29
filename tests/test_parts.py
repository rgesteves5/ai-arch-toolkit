"""Tests for _parts.py: one reading of a message's parts, and what each adapter sends for them."""

from __future__ import annotations

import base64
import json
import warnings
from datetime import date
from typing import Any

import pytest
from pydantic import BaseModel

from ai_arch_toolkit.core import RequestError, tool_result, user
from ai_arch_toolkit.core._content import CachePart, assistant, cache, document, image
from ai_arch_toolkit.core._parts import json_text, media_type, whole_text
from ai_arch_toolkit.core._providers import create_provider
from tests.provider_calls import prepare

PNG = b"\x89PNG\r\n\x1a\n" + b"\0" * 16
JPEG = b"\xff\xd8\xff" + b"\0" * 16
PDF = b"%PDF-1.4 page"
WEB = "https://example.com/report.pdf"
DATA_URL = "data:application/pdf;base64," + base64.b64encode(PDF).decode()

CLAUDE, GPT, GEMINI, GROK, LOCAL = (
    "claude-sonnet-5-6",
    "gpt-6.2-sol",
    "gemini-3.8-flash",
    "grok-4.7",
    "llama3",
)


def sent(model: str, messages: list[dict[str, Any]], **options: Any) -> Any:
    """The messages the adapter of ``model`` puts in its request."""
    local = {"base_url": "http://127.0.0.1:1/v1"} if model == LOCAL else {}
    adapter = create_provider(model, api_key="k", **local)
    options.setdefault("max_tokens", 100)
    prepared = prepare(adapter, messages, **options).params
    if model == GROK:
        return prepared.messages
    return next(prepared[key] for key in ("messages", "input", "contents") if key in prepared)


def after_call(output: Any, arguments: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """A turn that called a tool, and its result."""
    call = {"id": "c1", "name": "look", "input": arguments or {}}
    return [
        user("q"),
        {"role": "assistant", "content": "", "tool_calls": [call]},
        tool_result(output, tool_use_id="c1", name="look"),
    ]


class TestDocuments:
    def test_claude_gets_an_address_as_one(self) -> None:
        [message] = sent(CLAUDE, [user([document(WEB, name="r")])])
        assert message["content"] == [
            {"type": "document", "title": "r", "source": {"type": "url", "url": WEB}}
        ]

    @pytest.mark.parametrize("source", [PDF, DATA_URL, base64.b64encode(PDF).decode()])
    def test_the_same_file_goes_the_same_way_however_it_was_given(self, source: Any) -> None:
        encoded = base64.b64encode(PDF).decode()
        messages = [user([document(source)])]

        assert sent(CLAUDE, messages)[0]["content"][0]["source"]["data"] == encoded
        assert sent(GPT, messages)[0]["content"][0]["file_data"] == DATA_URL
        assert sent(LOCAL, messages)[0]["content"][0]["file"]["file_data"] == DATA_URL
        assert sent(GEMINI, messages)[0].parts[0].inline_data.data == PDF

    def test_a_text_document_goes_to_claude_as_text(self) -> None:
        [message] = sent(CLAUDE, [user([document("olá".encode(), media_type="text/markdown")])])
        source = {"type": "text", "media_type": "text/plain", "data": "olá"}
        assert message["content"][0]["source"] == source

    def test_an_address_reaches_the_providers_that_fetch_it(self) -> None:
        messages = [user([document(WEB)])]
        assert sent(GPT, messages)[0]["content"] == [{"type": "input_file", "file_url": WEB}]
        assert sent(GEMINI, messages)[0].parts[0].file_data.file_uri == WEB
        with pytest.raises(RequestError, match="pass its bytes"):
            sent(LOCAL, messages)

    @pytest.mark.parametrize("model", [CLAUDE, GPT, GEMINI, LOCAL])
    @pytest.mark.parametrize("source", ["not base64!", "data:application/pdf;base64"])
    def test_what_is_not_a_file_is_refused(self, model: str, source: str) -> None:
        with pytest.raises(RequestError, match="must be base64"):
            sent(model, [user([document(source)])])


class TestImages:
    def test_the_bytes_say_what_they_are(self) -> None:
        """A provider refuses an image whose declared type is another, and PNG is the default."""
        assert media_type(image(JPEG)) == "image/jpeg"
        assert media_type(image("data:image/jpeg;base64,AAAA")) == "image/jpeg"
        source = sent(CLAUDE, [user([image(JPEG)])])[0]["content"][0]["source"]
        assert source["media_type"] == "image/jpeg"

    def test_a_data_url_goes_to_claude_as_base64(self) -> None:
        url = "data:image/png;base64," + base64.b64encode(PNG).decode()
        source = sent(CLAUDE, [user([image(url)])])[0]["content"][0]["source"]
        assert source == {
            "type": "base64",
            "media_type": "image/png",
            "data": base64.b64encode(PNG).decode(),
        }


class TestToolResults:
    @pytest.mark.parametrize(
        "text", ["3.10", "007", "true", "null", '"quoted"', "NaN", "1e999", "", "9007199254740993"]
    )
    def test_gemini_reads_a_text_as_the_tool_wrote_it(self, text: str) -> None:
        part = sent(GEMINI, after_call(text))[-1].parts[0]
        assert part.function_response.response == {"result": text}

    @pytest.mark.parametrize(
        "text", ['{"a": 1, "a": 2}', '{"a": NaN}', '{"id": 9007199254740993}', '{"a": 1e999}']
    )
    def test_gemini_gets_as_text_the_json_it_would_change(self, text: str) -> None:
        part = sent(GEMINI, after_call(text))[-1].parts[0]
        assert part.function_response.response == {"result": text}

    def test_gemini_gets_json_as_json(self) -> None:
        part = sent(GEMINI, after_call('{"a": [1, 2.5, null]}'))[-1].parts[0]
        assert part.function_response.response == {"a": [1, 2.5, None]}

    def test_an_image_reaches_the_providers_that_read_one(self) -> None:
        messages = after_call(["see", image(PNG)])
        encoded = base64.b64encode(PNG).decode()

        text, picture = sent(CLAUDE, messages)[-1]["content"][0]["content"]
        assert text == {"type": "text", "text": "see"}
        assert picture["source"]["data"] == encoded
        assert sent(GPT, messages)[-1]["output"] == [
            {"type": "input_text", "text": "see"},
            {"type": "input_image", "image_url": f"data:image/png;base64,{encoded}"},
        ]
        response = sent(GEMINI, messages)[-1].parts[0].function_response
        assert response.response == {"result": "see"}
        assert response.parts[0].inline_data.data == PNG

    @pytest.mark.parametrize("model", [LOCAL, GROK])
    def test_the_others_refuse_it(self, model: str) -> None:
        with pytest.raises(RequestError, match="user message after it"):
            sent(model, after_call(["see", image(PNG)]))

    @pytest.mark.parametrize(
        ("value", "text"),
        [
            ({"day": date(2026, 1, 2)}, '{"day": "2026-01-02"}'),
            (["ação"], '["ação"]'),
            (None, "null"),
        ],
    )
    def test_a_value_is_written_as_json(self, value: Any, text: str) -> None:
        assert sent(LOCAL, after_call(value))[-1]["content"] == text
        assert sent(CLAUDE, after_call(value))[-1]["content"][0]["content"] == text

    def test_claudes_own_blocks_go_as_they_are(self) -> None:
        blocks = [{"type": "search_result", "source": "s", "title": "t", "content": []}]
        assert sent(CLAUDE, after_call(blocks))[-1]["content"][0]["content"] == blocks


class TestText:
    @pytest.mark.parametrize("model", [CLAUDE, GPT, GEMINI, GROK, LOCAL])
    def test_a_part_no_provider_knows_is_refused(self, model: str) -> None:
        block = {"type": "image_url", "image_url": {"url": "x"}}
        with pytest.raises(RequestError, match="not a 'image_url' block"):
            sent(model, [user([block])])

    def test_a_tuple_of_parts_is_its_parts(self) -> None:
        message = {"role": "user", "content": ("a", image(PNG))}
        assert [part["type"] for part in sent(LOCAL, [message])[0]["content"]] == [
            "text",
            "image_url",
        ]

    def test_accents_in_a_replayed_call_stay_as_written(self) -> None:
        messages = after_call("ok", {"q": "ação"})
        assert sent(LOCAL, messages)[1]["tool_calls"][0]["function"]["arguments"] == (
            '{"q": "ação"}'
        )
        assert sent(GPT, messages)[1]["arguments"] == '{"q": "ação"}'

    def test_claude_gets_no_empty_text(self) -> None:
        wire = sent(CLAUDE, [user("q"), assistant(""), user(["", "r"])])
        assert wire == [
            {"role": "user", "content": "q"},
            {"role": "user", "content": [{"type": "text", "text": "r"}]},
        ]


class TestAnotherModelsHistory:
    def test_gemini_3_is_told_a_call_has_no_signature(self) -> None:
        """Without one, a conversation that comes from another model is a 400."""
        messages = after_call("ok")
        messages[1]["tool_calls"].append({"id": "c2", "name": "look", "input": {}})
        first, second = sent(GEMINI, messages)[1].parts
        assert first.thought_signature == b"skip_thought_signature_validator"
        assert second.thought_signature is None
        old = sent("gemini-2.5-flash", messages)[1].parts[0]
        assert old.thought_signature is None


class TestBrokenCharacters:
    @pytest.mark.parametrize(
        ("text", "whole"),
        [
            ("ok \ud83d", "ok \ufffd"),
            ("\ude00 after", "\ufffd after"),
            ("\ud83d\ude00", "\U0001f600"),
            ("ação", "ação"),
        ],
    )
    def test_half_a_character_is_replaced(self, text: str, whole: str) -> None:
        assert whole_text(text) == whole
        assert whole_text({"a": [text, CachePart(text)]}) == {"a": [whole, CachePart(whole)]}

    def test_what_holds_none_is_not_copied(self) -> None:
        messages = [user(["ação", image(PNG), cache("x")]), *after_call("ok")]
        assert whole_text(messages) is messages


class TestJsonText:
    def test_what_json_has_no_form_for(self) -> None:
        class Point(BaseModel):
            x: int
            day: date

        value = {"p": Point(x=1, day=date(2026, 1, 2)), "s": {3}, "e": ValueError("no")}
        assert json.loads(json_text(value)) == {
            "p": {"x": 1, "day": "2026-01-02"},
            "s": [3],
            "e": "no",
        }


def test_no_adapter_warns_about_a_plain_conversation() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for model in (CLAUDE, GPT, GEMINI, GROK, LOCAL):
            sent(model, after_call("ok"))
