"""OpenTelemetry tracing middleware — no-op when otel is not installed."""

from __future__ import annotations

import time
from typing import Any

from ai_arch_toolkit.core._middleware import Request
from ai_arch_toolkit.core._response import Response

try:
    from opentelemetry import trace

    _HAS_OTEL = True
except ImportError:
    trace = None  # type: ignore[assignment]
    _HAS_OTEL = False


class TracingMiddleware:
    """Creates OpenTelemetry spans for LLM calls. No-op if otel not installed."""

    def __init__(self, tracer_name: str = "ai_arch_toolkit") -> None:
        if _HAS_OTEL and trace is not None:
            self._tracer: Any = trace.get_tracer(tracer_name)
        else:
            self._tracer = None
        self._key = f"otel_span_{id(self)}"  # two tracers on one LLM each keep their own span

    def before(self, request: Request) -> Request:
        if not self._tracer:
            return request
        span = self._tracer.start_span(
            f"llm.{request.model}",
            attributes={
                "llm.model": request.model,
                "llm.message_count": len(request.messages),
            },
        )
        request.state[self._key] = (span, time.monotonic())
        return request

    def on_error(self, request: Request, error: BaseException) -> None:
        """End the span of a call that failed or was abandoned, with its error."""
        span, start = request.state.pop(self._key, (None, 0.0))
        if span is None or trace is None:
            return
        span.set_attribute("llm.duration_s", time.monotonic() - start)
        span.set_attribute("error.type", type(error).__name__)
        span.record_exception(error)
        span.set_status(trace.StatusCode.ERROR, str(error))
        span.end()

    def after(self, request: Request, response: Response) -> Response:
        span, start = request.state.pop(self._key, (None, 0.0))
        if span is None:
            return response
        span.set_attribute("llm.input_tokens", response.usage.input_tokens)
        span.set_attribute("llm.output_tokens", response.usage.output_tokens)
        if response.cost is not None:  # unknown is not free: the span then says no cost
            span.set_attribute("llm.cost", response.cost)
        span.set_attribute("llm.duration_s", time.monotonic() - start)
        span.end()
        return response

    async def abefore(self, request: Request) -> Request:
        return self.before(request)

    async def aafter(self, request: Request, response: Response) -> Response:
        return self.after(request, response)
