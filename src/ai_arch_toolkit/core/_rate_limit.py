"""Proactive rate limiting middleware using token bucket algorithm."""

from __future__ import annotations

import asyncio
import threading
import time

from ai_arch_toolkit.core._middleware import Request
from ai_arch_toolkit.core._response import Response

# One limiter serves calls on any loop. The lock is the module's, so that a limiter can be copied.
_COUNTING = threading.Lock()


class RateLimitMiddleware:
    """Proactive rate limiter using token bucket.

    .. note::
        Rate limiting happens in the async ``abefore`` hook, which runs before the
        provider is called for ``LLM.complete()``, ``LLM.stream()``,
        ``LLM.stream_events()``, and their sync wrappers. The sync ``before()``
        hook is a pass-through. It runs once per call, so the retries of a call, and its fallbacks
        given by name, take no permit of their own. A fallback ``LLM`` with a limiter takes one.

    Args:
        requests_per_minute: Maximum sustained rate of calls.
        burst: Maximum burst size (defaults to ``int(requests_per_minute)``, at least 1).
    """

    def __init__(self, requests_per_minute: float, burst: int | None = None) -> None:
        if requests_per_minute <= 0:
            raise ValueError(f"requests_per_minute must be positive, got {requests_per_minute}")
        if burst is not None and burst <= 0:
            raise ValueError(f"burst must be positive, got {burst}")

        self._rate = requests_per_minute / 60.0  # tokens/sec
        self._burst = burst or max(1, int(requests_per_minute))
        self._tokens = float(self._burst)
        self._last_refill = time.monotonic()

    def _refill(self) -> None:
        now = time.monotonic()
        self._tokens = min(self._burst, self._tokens + (now - self._last_refill) * self._rate)
        self._last_refill = now

    def before(self, request: Request) -> Request:
        return request

    def after(self, request: Request, response: Response) -> Response:
        return response

    async def abefore(self, request: Request) -> Request:
        with _COUNTING:
            self._refill()
            self._tokens -= 1.0  # below zero: the calls already waiting for theirs
            wait = -self._tokens / self._rate
        if wait > 0:
            try:
                await asyncio.sleep(wait)
            except asyncio.CancelledError:
                with _COUNTING:
                    self._tokens += 1.0
                raise
        return request

    async def aafter(self, request: Request, response: Response) -> Response:
        return response
