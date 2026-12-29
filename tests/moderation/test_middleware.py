"""Tests for ModerationMiddleware."""

from __future__ import annotations

import pytest

from ai_arch_toolkit.core import ToolCall, ToolGroup
from ai_arch_toolkit.core._content import cache, document, image
from ai_arch_toolkit.core._middleware import Request
from ai_arch_toolkit.core._moderation import ModerationError, ModerationResult
from ai_arch_toolkit.core._response import Response, Usage
from ai_arch_toolkit.toolkit.agents import Agent, ReasoningSpec
from ai_arch_toolkit.toolkit.moderation._middleware import ModerationMiddleware
from tests.fake_provider import fake_llm


def _make_request(user_text: str | list) -> Request:
    content = user_text
    return Request(
        messages=[{"role": "user", "content": content}],
        system=None,
        tools=None,
        model="test-model",
    )


def _make_response(text: str) -> Response:
    return Response(
        text=text,
        model="test-model",
        stop_reason="end_turn",
        usage=Usage(input_tokens=0, output_tokens=0),
    )


class FakeModerator:
    """Configurable mock moderator."""

    def __init__(self, result: ModerationResult) -> None:
        self._result = result
        self.called_with: str | None = None

    async def moderate(self, text: str) -> ModerationResult:
        self.called_with = text
        return self._result


UNFLAGGED = ModerationResult(flagged=False, categories=[])
FLAGGED = ModerationResult(
    flagged=True,
    categories=["violence"],
    explanation="violent content",
)


class TestModerationMiddleware:
    def test_both_none_raises(self) -> None:
        with pytest.raises(ValueError, match="At least one"):
            ModerationMiddleware()

    # --- Input moderation ---

    async def test_input_raise_on_flagged(self) -> None:
        mod = FakeModerator(FLAGGED)
        mw = ModerationMiddleware(input=mod, on_flagged="raise")
        with pytest.raises(ModerationError):
            await mw.abefore(_make_request("bad text"))

    async def test_input_warn_on_flagged(self) -> None:
        mod = FakeModerator(FLAGGED)
        mw = ModerationMiddleware(input=mod, on_flagged="warn")
        result = await mw.abefore(_make_request("bad text"))
        assert result is not None  # passes through

    async def test_input_unflagged_passes(self) -> None:
        mod = FakeModerator(UNFLAGGED)
        mw = ModerationMiddleware(input=mod, on_flagged="raise")
        req = _make_request("hello")
        result = await mw.abefore(req)
        assert result is req

    async def test_no_input_moderator(self) -> None:
        mod = FakeModerator(FLAGGED)
        mw = ModerationMiddleware(output=mod)
        req = _make_request("text")
        result = await mw.abefore(req)
        assert result is req

    # --- Output moderation ---

    async def test_output_raise_on_flagged(self) -> None:
        mod = FakeModerator(FLAGGED)
        mw = ModerationMiddleware(output=mod, on_flagged="raise")
        req = _make_request("q")
        with pytest.raises(ModerationError):
            await mw.aafter(req, _make_response("bad response"))

    async def test_output_warn_on_flagged(self) -> None:
        mod = FakeModerator(FLAGGED)
        mw = ModerationMiddleware(output=mod, on_flagged="warn")
        req = _make_request("q")
        resp = _make_response("bad response")
        result = await mw.aafter(req, resp)
        assert result is resp

    async def test_no_output_moderator(self) -> None:
        mod = FakeModerator(FLAGGED)
        mw = ModerationMiddleware(input=mod)
        req = _make_request("q")
        resp = _make_response("text")
        result = await mw.aafter(req, resp)
        assert result is resp

    async def test_empty_output_skips(self) -> None:
        mod = FakeModerator(FLAGGED)
        mw = ModerationMiddleware(output=mod, on_flagged="raise")
        req = _make_request("q")
        resp = _make_response("")
        result = await mw.aafter(req, resp)
        assert result is resp
        assert mod.called_with is None

    # --- Sync stubs ---

    def test_sync_before_passthrough(self) -> None:
        mod = FakeModerator(UNFLAGGED)
        mw = ModerationMiddleware(input=mod)
        req = _make_request("text")
        assert mw.before(req) is req

    def test_sync_after_passthrough(self) -> None:
        mod = FakeModerator(UNFLAGGED)
        mw = ModerationMiddleware(input=mod)
        req = _make_request("text")
        resp = _make_response("reply")
        assert mw.after(req, resp) is resp

    # --- Text extraction ---

    async def test_text_extraction_string(self) -> None:
        mod = FakeModerator(UNFLAGGED)
        mw = ModerationMiddleware(input=mod)
        await mw.abefore(_make_request("hello world"))
        assert mod.called_with == "hello world"

    async def test_text_extraction_multimodal(self) -> None:
        mod = FakeModerator(UNFLAGGED)
        mw = ModerationMiddleware(input=mod)
        content = [{"type": "text", "text": "hello"}, {"type": "text", "text": "world"}]
        await mw.abefore(_make_request(content))
        assert mod.called_with == "hello world"

    async def test_no_user_message(self) -> None:
        mod = FakeModerator(UNFLAGGED)
        mw = ModerationMiddleware(input=mod)
        req = Request(
            messages=[{"role": "assistant", "content": "hi"}],
            system=None,
            tools=None,
            model="test",
        )
        result = await mw.abefore(req)
        assert result is req
        assert mod.called_with is None

    @pytest.mark.parametrize(
        ("content", "screened"),
        [
            (["plain"], "plain"),
            (["look", image(b"\x89PNG")], "look"),
            ([cache("cached")], "cached"),
            (("a", "b"), "a b"),
            ([document(b"in a file", media_type="text/plain")], "in a file"),
            ([document(b"%PDF")], None),
        ],
    )
    async def test_every_form_of_text_is_screened(self, content, screened) -> None:
        """Text in a list went to the model with nothing moderated."""
        mod = FakeModerator(UNFLAGGED)
        await ModerationMiddleware(input=mod).abefore(_make_request(content))
        assert mod.called_with == screened


class _Records:
    def __init__(self) -> None:
        self.texts: list[str] = []

    async def moderate(self, text: str) -> ModerationResult:
        self.texts.append(text)
        return FLAGGED if "bad" in text else UNFLAGGED


class TestAToolLoop:
    """RD33: the question was moderated in every turn, and no tool result ever was."""

    @staticmethod
    async def _run(moderator: _Records, result: str = "found", **options):
        def look() -> str:
            return result

        call = Response(text="", tool_calls=(ToolCall(id="c", name="look", input={}),))
        llm, provider = fake_llm(call, Response(text="done"), call, Response(text="done"))
        llm._middleware = [ModerationMiddleware(input=moderator, **options)]
        agent = Agent(ReasoningSpec(strategy="react"), llm=llm, tools=ToolGroup(look))
        return await agent.run("question"), provider, agent

    async def test_the_question_is_screened_once_a_run(self) -> None:
        moderator = _Records()
        _, _, agent = await self._run(moderator)
        assert moderator.texts == ["question"]
        await agent.run("question")
        assert moderator.texts == ["question", "question"]

    async def test_what_a_tool_returned_is_screened_when_asked(self) -> None:
        moderator = _Records()
        await self._run(moderator, tool_results=True)
        assert moderator.texts == ["question", "found"]

    async def test_a_flagged_result_never_reaches_the_model(self) -> None:
        result, provider, _ = await self._run(_Records(), "bad words", tool_results=True)
        assert result.errors
        assert provider.calls == 1

    async def test_a_question_no_turn_screened_is_screened(self) -> None:
        moderator = _Records()
        messages = [
            {"role": "user", "content": "resumed"},
            {"role": "assistant", "content": "", "tool_calls": []},
            {"role": "tool", "content": "found"},
        ]
        request = Request(messages=messages, system=None, tools=None, model="m")
        middleware = ModerationMiddleware(input=moderator)
        await middleware.abefore(request)
        await middleware.abefore(request)
        assert moderator.texts == ["resumed"]
