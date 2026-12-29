"""Tests for _middleware.py — request/response hooks."""

from __future__ import annotations

from dataclasses import replace
from unittest.mock import patch

import pytest

from ai_arch_toolkit.core._exceptions import RequestError
from ai_arch_toolkit.core._llm import LLM
from ai_arch_toolkit.core._metering._scope import MeterScope
from ai_arch_toolkit.core._middleware import Request, _run_aafter, _run_abefore
from ai_arch_toolkit.core._response import Response
from tests.fake_provider import FakeProvider, fake_llm

# ---------------------------------------------------------------------------
# Request dataclass
# ---------------------------------------------------------------------------


class TestRequest:
    def test_fields(self):
        req = Request(
            messages=[{"role": "user", "content": "Hi"}],
            system="Be helpful",
            tools=None,
            model="gpt-4o",
        )
        assert req.model == "gpt-4o"
        assert req.system == "Be helpful"
        assert req.kwargs == {}

    def test_frozen(self):
        req = Request(messages=[], system=None, tools=None, model="gpt-4o")
        with pytest.raises(AttributeError):
            req.model = "other"  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Sync-only middleware
# ---------------------------------------------------------------------------


class _AddSystemMW:
    """Test middleware that adds a system instruction."""

    def before(self, request: Request) -> Request:
        return replace(request, system="injected system")

    def after(self, request: Request, response: Response) -> Response:
        return response


class _UpperTextMW:
    """Test middleware that uppercases response text."""

    def before(self, request: Request) -> Request:
        return request

    def after(self, request: Request, response: Response) -> Response:
        return Response(text=response.text.upper())


class TestSyncHooksThroughTheAsyncRunners:
    """Sync-only middleware runs through the same async runners every LLM call uses."""

    async def test_before_hooks_run_in_order(self):
        class First:
            def before(self, r: Request) -> Request:
                return replace(r, system="first")

        class Second:
            def before(self, r: Request) -> Request:
                return replace(r, system=f"{r.system}+second")

        req = Request(messages=[], system=None, tools=None, model="x")
        result = await _run_abefore([First(), Second()], req)
        assert result.system == "first+second"

    async def test_after_hook_rewrites_the_response(self):
        req = Request(messages=[], system=None, tools=None, model="x")
        result = await _run_aafter([_UpperTextMW()], req, Response(text="hello"))
        assert result.text == "HELLO"

    async def test_after_hooks_run_in_reverse_order(self):
        class Tag:
            def __init__(self, tag: str) -> None:
                self._tag = tag

            def after(self, r: Request, response: Response) -> Response:
                return Response(text=response.text + self._tag)

        req = Request(messages=[], system=None, tools=None, model="x")
        result = await _run_aafter([Tag("a"), Tag("b")], req, Response(text=""))
        assert result.text == "ba"


# ---------------------------------------------------------------------------
# Async middleware runners
# ---------------------------------------------------------------------------


class _AsyncMW:
    """Middleware with async hooks."""

    async def abefore(self, request: Request) -> Request:
        return replace(request, system="async_injected")

    async def aafter(self, request: Request, response: Response) -> Response:
        return Response(text=response.text + "_async")

    def before(self, request: Request) -> Request:
        return request

    def after(self, request: Request, response: Response) -> Response:
        return response


class TestRunAbefore:
    async def test_async_hook(self):
        req = Request(messages=[], system=None, tools=None, model="x")
        result = await _run_abefore([_AsyncMW()], req)
        assert result.system == "async_injected"

    async def test_falls_back_to_sync(self):
        req = Request(messages=[], system=None, tools=None, model="x")
        result = await _run_abefore([_AddSystemMW()], req)
        assert result.system == "injected system"


class TestRunAafter:
    async def test_async_hook(self):
        req = Request(messages=[], system=None, tools=None, model="x")
        resp = Response(text="hi")
        result = await _run_aafter([_AsyncMW()], req, resp)
        assert result.text == "hi_async"


# ---------------------------------------------------------------------------
# LLM integration
# ---------------------------------------------------------------------------


class TestLLMMiddlewareIntegration:
    @patch("ai_arch_toolkit.core._llm.create_provider")
    async def test_before_hook_modifies_request(self, mock_create):
        provider = FakeProvider(Response(text="ok"), model="gpt-4o")
        mock_create.return_value = provider

        llm = LLM("gpt-4o", api_key="test", middleware=[_AddSystemMW()])
        await llm.complete("Hi")

        assert provider.last.system == "injected system"

    @patch("ai_arch_toolkit.core._llm.create_provider")
    async def test_after_hook_modifies_response(self, mock_create):
        mock_create.return_value = FakeProvider(Response(text="hello"), model="gpt-4o")

        llm = LLM("gpt-4o", api_key="test", middleware=[_UpperTextMW()])
        result = await llm.complete("Hi")
        assert result.text == "HELLO"


class _Rebuilds:
    """A hook that builds a new ``Request`` field by field, knowing none of the newer ones."""

    def before(self, request: Request) -> Request:
        return Request(
            messages=request.messages,
            system="added",
            tools=request.tools,
            model=request.model,
            kwargs=request.kwargs,
        )

    def after(self, request: Request, response: Response) -> Response:
        return response


class _Notes:
    """A hook that keeps something between ``before`` and ``after``."""

    def __init__(self) -> None:
        self.read: list[object] = []

    def before(self, request: Request) -> Request:
        request.state["note"] = 7
        return request

    def after(self, request: Request, response: Response) -> Response:
        self.read.append(request.state.get("note"))
        return response


class TestWhatAHookLeavesOut:
    async def test_an_image_generation_stays_one(self):
        """RC15: without its options the call went out as a chat."""
        provider = FakeProvider(images=True, model="gpt-image-2")
        llm = LLM("gpt-image-2", api_key="k", middleware=[_Rebuilds()])
        llm._provider = provider

        await llm.generate_image("a cat")

        assert provider.last.image is not None
        assert provider.last.system == "added"

    async def test_the_state_reaches_after(self):
        notes = _Notes()
        llm, provider = fake_llm()
        llm._middleware = [notes, _Rebuilds()]

        await llm.complete("hi")

        assert notes.read == [7]
        assert "note" not in provider.last.kwargs


class TestPreparedAfterTheHooks:
    """RC27: a request only the middleware makes valid."""

    class _NeedsSystem(FakeProvider):
        def __init__(self) -> None:
            super().__init__()
            self.prepared = 0

        def prepare(self, request: Request) -> Request:
            self.prepared += 1
            if request.system is None:
                raise RequestError("needs a system prompt")
            return request

    async def test_complete(self):
        provider = self._NeedsSystem()
        llm, _ = fake_llm()
        llm._provider, llm._middleware = provider, [_Rebuilds()]

        assert (await llm.complete("hi")).text == "ok"
        assert provider.prepared == 1

    async def test_stream(self):
        llm, _ = fake_llm()
        llm._provider, llm._middleware = self._NeedsSystem(), [_Rebuilds()]

        async with MeterScope() as scope:
            assert [text async for text in llm.stream("hi")] == ["ok"]
        assert scope.snapshot().llm_calls == 1

    async def test_without_hooks_a_stream_is_refused_at_once(self):
        llm, _ = fake_llm()
        llm._provider = self._NeedsSystem()

        with pytest.raises(RequestError, match="needs a system"):
            llm.stream("hi")


async def test_whatever_an_adapter_raises_before_sending_is_a_request_error():
    """RC23: a raw exception escaped the handlers of ``RequestError`` and the fallbacks."""

    class Breaks(FakeProvider):
        def prepare(self, request: Request) -> Request:
            raise KeyError("input_schema")

    llm, _ = fake_llm()
    llm._provider = Breaks()
    with pytest.raises(RequestError, match="input_schema"):
        await llm.complete("hi")


async def test_a_broken_character_does_not_reach_the_adapter():
    """RD27: one in a tool result failed every later request of the conversation."""
    llm, provider = fake_llm()
    await llm.complete("half \ud83d", system="\ud83d")
    assert provider.last.messages[0]["content"] == "half \ufffd"
    assert provider.last.system == "\ufffd"
