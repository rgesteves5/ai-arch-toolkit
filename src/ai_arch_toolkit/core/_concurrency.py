"""Run-scoped concurrency limiting for LLM inference.

A global ceiling on complete calls and initial stream dispatches, shared across a whole run —
every nested flow, agent, and fallback. This
protects a resource with a hard concurrency limit (a local GPU/CPU, a
rate-limited endpoint, a connection pool) *regardless of how the orchestration is
shaped or nested*. It is model-agnostic: it applies to cloud and local models
alike (default = unlimited, so it is inert until you opt in).

It is deliberately **leaf-level** — the slot is acquired around the single
provider call, never held across nested orchestration — so it cannot deadlock a
flow that fans out into nested flows. Contrast ``Flow(max_parallelism=...)``,
which bounds the *width* of one flow's fan-out (see ``toolkit/flow``).
"""

from __future__ import annotations

import asyncio
import threading
from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from types import TracebackType


class _Slots:
    """A semaphore for every event loop at once, first come first served.

    ``asyncio.Semaphore`` belongs to the first loop that waits on it, and one scope sees several:
    each ``*_sync`` call runs in a loop of its own, in a thread of its own inside a running loop.
    """

    __slots__ = ("_free", "_lock", "_waiting")

    def __init__(self, count: int) -> None:
        self._free = count
        self._lock = threading.Lock()
        self._waiting: deque[tuple[asyncio.AbstractEventLoop, asyncio.Future[None]]] = deque()

    async def acquire(self) -> None:
        with self._lock:
            if self._free > 0:
                self._free -= 1
                return
            loop = asyncio.get_running_loop()
            waiter = (loop, loop.create_future())
            self._waiting.append(waiter)
        try:
            await waiter[1]
        except asyncio.CancelledError:
            with self._lock:
                handed = waiter not in self._waiting
                if not handed:
                    self._waiting.remove(waiter)
            if handed:  # the slot came as the wait was cancelled: the next one takes it
                self.release()
            raise

    def release(self) -> None:
        with self._lock:
            while self._waiting:
                loop, future = self._waiting.popleft()
                try:
                    loop.call_soon_threadsafe(_grant, future)
                except RuntimeError:  # its loop closed while it waited
                    continue
                return
            self._free += 1


def _grant(future: asyncio.Future[None]) -> None:
    if not future.done():
        future.set_result(None)


# The ambient inference limiter. ``None`` means "no cap" (the default). A single
# instance is shared across every task spawned under the scope, because asyncio
# copies the context (same ContextVar value) into each child task.
_inference_sem: ContextVar[_Slots | None] = ContextVar("inference_sem", default=None)


@contextmanager
def inference_limit(max_concurrent: int) -> Iterator[None]:
    """Cap concurrent LLM inference calls within this scope and every nested one.

    Use it around a run to keep at most ``max_concurrent`` ``complete()`` calls in
    flight at any instant, no matter how many parallel steps, nested agents, or
    fallbacks are active::

        with inference_limit(2):            # e.g. a local GPU that handles 2 at a time
            result = agent.run_sync(task)   # never more than 2 concurrent inferences

    Nesting is allowed; the innermost scope wins (its own, independent semaphore).
    ``max_concurrent`` must be >= 1. Complete calls hold a slot for their whole dispatch.
    Streams hold it through the first item, releasing it before caller-controlled yields.
    """
    if max_concurrent < 1:
        raise ValueError(f"max_concurrent must be >= 1, got {max_concurrent}")
    token = _inference_sem.set(_Slots(max_concurrent))
    try:
        yield
    finally:
        _inference_sem.reset(token)


class inference_slot:
    """Async context manager: acquire the ambient inference semaphore, or no-op.

    Held only around the actual provider call, so it never spans nested
    orchestration. A no-op when no ``inference_limit`` scope is active.
    """

    __slots__ = ("_sem",)

    def __init__(self) -> None:
        self._sem: _Slots | None = None

    async def __aenter__(self) -> None:
        # Read once at acquire time and hold the same instance for release, so a
        # concurrent scope change can never mismatch acquire/release.
        self._sem = _inference_sem.get()
        if self._sem is not None:
            await self._sem.acquire()

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if self._sem is not None:
            self._sem.release()
