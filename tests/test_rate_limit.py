from __future__ import annotations

import asyncio
import copy
import pickle
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from ai_arch_toolkit.core import _rate_limit
from ai_arch_toolkit.core._middleware import Request
from ai_arch_toolkit.core._rate_limit import RateLimitMiddleware


def _make_request() -> Request:
    return Request(messages=[], system=None, tools=None, model="claude-sonnet-4-20250514")


class TestRateLimitValidation:
    def test_rejects_rpm_zero(self) -> None:
        with pytest.raises(ValueError, match="requests_per_minute must be positive"):
            RateLimitMiddleware(0)

    def test_rejects_negative_rpm(self) -> None:
        with pytest.raises(ValueError, match="requests_per_minute must be positive"):
            RateLimitMiddleware(-10)

    def test_rejects_burst_zero(self) -> None:
        with pytest.raises(ValueError, match="burst must be positive"):
            RateLimitMiddleware(60, burst=0)


class TestRateLimitPassThrough:
    def test_before_is_pass_through(self) -> None:
        mw = RateLimitMiddleware(60)
        request = _make_request()
        assert mw.before(request) is request

    def test_after_is_pass_through(self) -> None:
        mw = RateLimitMiddleware(60)
        request = _make_request()
        response = MagicMock()
        assert mw.after(request, response) is response


class TestRateLimitBurst:
    async def test_burst_allows_n_instant_then_waits(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        waits: list[float] = []

        async def sleep(seconds: float) -> None:
            waits.append(seconds)

        clock = SimpleNamespace(sleep=sleep, CancelledError=asyncio.CancelledError)
        monkeypatch.setattr(_rate_limit, "asyncio", clock)
        monkeypatch.setattr(_rate_limit, "time", SimpleNamespace(monotonic=lambda: 100.0))
        mw = RateLimitMiddleware(60, burst=3)
        for _ in range(5):
            await mw.abefore(_make_request())

        # Three pass at once; the next two wait their turns, at one a second.
        assert waits == pytest.approx([1.0, 2.0])


class TestRateLimitPace:
    async def test_less_than_one_a_minute_lets_the_first_call_through(self) -> None:
        """It started with room for none, and waited forever."""
        mw = RateLimitMiddleware(0.5)
        await asyncio.wait_for(mw.abefore(_make_request()), 1)

    def test_one_limiter_serves_one_run_after_another(self) -> None:
        mw = RateLimitMiddleware(60 * 100, burst=1)  # 100 a second

        async def five() -> None:
            await asyncio.gather(*[mw.abefore(_make_request()) for _ in range(5)])

        started = time.monotonic()
        asyncio.run(five())
        asyncio.run(five())
        assert time.monotonic() - started >= 0.08  # nine waits of 10 ms

    async def test_a_cancelled_wait_gives_its_turn_back(self) -> None:
        mw = RateLimitMiddleware(60, burst=1)
        await mw.abefore(_make_request())
        waiting = asyncio.create_task(mw.abefore(_make_request()))
        await asyncio.sleep(0)
        waiting.cancel()
        await asyncio.gather(waiting, return_exceptions=True)
        assert mw._tokens > -0.5


async def test_a_limiter_can_be_copied() -> None:
    """A state that holds one is forked with a deep copy."""
    limiter = RateLimitMiddleware(60, burst=1)
    await limiter.abefore(_make_request())

    other = copy.deepcopy(limiter)

    await asyncio.wait_for(pickle.loads(pickle.dumps(limiter)).abefore(_make_request()), 5)
    assert other._tokens == limiter._tokens
