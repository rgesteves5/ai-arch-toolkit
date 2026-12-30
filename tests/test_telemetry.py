from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from ai_arch_toolkit.core._exceptions import APIError
from ai_arch_toolkit.core._middleware import Request
from ai_arch_toolkit.core._response import Response, Usage
from ai_arch_toolkit.core._telemetry import TracingMiddleware
from tests.fake_provider import fake_llm


def _make_request(**overrides):
    defaults = dict(
        messages=[{"role": "user", "content": "hi"}],
        system=None,
        tools=None,
        model="claude-sonnet-4-20250514",
        kwargs={},
    )
    defaults.update(overrides)
    return Request(**defaults)


def _make_response(**overrides):
    defaults = dict(
        text="hello",
        usage=Usage(input_tokens=10, output_tokens=20),
        cost=0.001,
    )
    defaults.update(overrides)
    return Response(**defaults)


class TestTracingMiddlewareNoOtel:
    """TracingMiddleware is a no-op when OpenTelemetry is not installed."""

    @patch("ai_arch_toolkit.core._telemetry._HAS_OTEL", False)
    def test_noop_when_otel_not_installed(self):
        mw = TracingMiddleware()
        request = _make_request()

        result = mw.before(request)

        assert result is request
        assert "_otel_span" not in result.kwargs

        response = _make_response()
        result_resp = mw.after(request, response)
        assert result_resp is response


class TestTracingMiddlewareWithOtel:
    """TracingMiddleware creates spans when OpenTelemetry is available."""

    @patch("ai_arch_toolkit.core._telemetry._HAS_OTEL", True)
    @patch("ai_arch_toolkit.core._telemetry.trace", create=True)
    def test_span_created_when_otel_available(self, mock_trace):
        mock_tracer = MagicMock()
        mock_trace.get_tracer.return_value = mock_tracer

        mw = TracingMiddleware()
        request = _make_request()

        result = mw.before(request)

        mock_tracer.start_span.assert_called_once()
        assert result.kwargs == {}  # nothing of the span reaches the provider

    @patch("ai_arch_toolkit.core._telemetry._HAS_OTEL", True)
    @patch("ai_arch_toolkit.core._telemetry.trace", create=True)
    async def test_a_call_ends_its_span_with_its_usage(self, mock_trace):
        span = mock_trace.get_tracer.return_value.start_span.return_value
        llm, provider = fake_llm(_make_response())
        llm._middleware = [TracingMiddleware()]

        await llm.complete("hi")

        assert not any(name.startswith("_") for name in provider.last.kwargs)
        span.set_attribute.assert_any_call("llm.input_tokens", 10)
        span.set_attribute.assert_any_call("llm.output_tokens", 20)
        span.end.assert_called_once()

    @pytest.mark.parametrize(("cost", "said"), [(None, {}), (0.0, {0.0}), (0.3, {0.3})])
    @patch("ai_arch_toolkit.core._telemetry._HAS_OTEL", True)
    @patch("ai_arch_toolkit.core._telemetry.trace", create=True)
    def test_an_unknown_cost_is_left_out_of_the_span(self, mock_trace, cost, said):
        span = mock_trace.get_tracer.return_value.start_span.return_value
        mw = TracingMiddleware()
        request = _make_request()

        mw.before(request)
        mw.after(request, _make_response(cost=cost))

        attributes = [call.args for call in span.set_attribute.call_args_list]
        assert {value for name, value in attributes if name == "llm.cost"} == set(said)
        assert ("llm.input_tokens", 10) in attributes

    @patch("ai_arch_toolkit.core._telemetry._HAS_OTEL", True)
    @patch("ai_arch_toolkit.core._telemetry.trace", create=True)
    async def test_a_failed_call_ends_its_span_too(self, mock_trace):
        span = mock_trace.get_tracer.return_value.start_span.return_value
        failure = APIError(400, "no")
        llm, _ = fake_llm(failure)
        llm._middleware = [TracingMiddleware()]

        with pytest.raises(APIError):
            await llm.complete("hi")

        span.record_exception.assert_called_once_with(failure)
        span.end.assert_called_once()

    @patch("ai_arch_toolkit.core._telemetry._HAS_OTEL", True)
    @patch("ai_arch_toolkit.core._telemetry.trace", create=True)
    async def test_a_call_another_hook_stops_ends_its_span(self, mock_trace):
        class Refuses:
            def before(self, request):
                raise PermissionError("blocked")

        span = mock_trace.get_tracer.return_value.start_span.return_value
        llm, provider = fake_llm()
        llm._middleware = [TracingMiddleware(), Refuses()]

        with pytest.raises(PermissionError):
            await llm.complete("hi")

        assert provider.calls == 0
        span.end.assert_called_once()


class TestTracingMiddlewareAsync:
    """Async hooks delegate to sync implementations."""

    @patch("ai_arch_toolkit.core._telemetry._HAS_OTEL", False)
    async def test_abefore_delegates_to_before(self):
        mw = TracingMiddleware()
        request = _make_request()

        result = await mw.abefore(request)

        assert result is request
        assert "_otel_span" not in result.kwargs
