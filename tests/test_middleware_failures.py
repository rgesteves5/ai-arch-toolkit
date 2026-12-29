"""``on_error``, plain or async, is told of a call that failed or was given up after its
``before``, in place of its ``after``."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any

import pytest

from ai_arch_toolkit import Flow, Policy, Response, Result, State, Step
from ai_arch_toolkit.core import StateSnapshot
from ai_arch_toolkit.core._exceptions import TransportError as Lost
from ai_arch_toolkit.core._middleware import Request
from tests.fake_provider import Reply, fake_llm


class Hook:
    """Logs what it is told; ``fails`` names the hook that raises."""

    def __init__(self, name: str, log: list[str], fails: str = "") -> None:
        self.name, self.log, self.fails = name, log, fails

    def _tell(self, what: str) -> None:
        if self.fails == what:
            raise ValueError(f"{self.name}.{what}")
        self.log.append(f"{self.name}.{what}")

    def before(self, request: Request) -> Request:
        self._tell("before")
        return request

    def after(self, request: Request, response: Response) -> Response:
        self._tell("after")
        return response

    def on_error(self, request: Request, error: BaseException) -> None:
        self._tell("on_error")


class AsyncHook(Hook):
    async def on_error(self, request: Request, error: BaseException) -> None:  # type: ignore[override]
        await asyncio.sleep(0)
        self._tell("on_error")


class SlowHook(Hook):
    """Its ``on_error`` takes ``wait`` seconds, as one that gives a connection back may."""

    wait = 0.05

    async def on_error(self, request: Request, error: BaseException) -> None:  # type: ignore[override]
        self._tell("closing")
        await asyncio.sleep(self.wait)
        self._tell("closed")


async def test_a_second_cancel_cuts_one_hook_and_the_others_are_told():
    log: list[str] = []
    chain = [Hook("a", log), SlowHook("b", log), Hook("c", log)]
    llm, provider = fake_llm(Reply(hold=asyncio.Event()), middleware=chain)
    call = asyncio.create_task(llm.complete("hi"))
    await provider.entered.wait()
    call.cancel()
    await asyncio.sleep(0.01)
    call.cancel()
    with pytest.raises(asyncio.CancelledError):
        await call
    assert log[3:] == ["c.on_error", "b.closing", "a.on_error"]


async def test_a_cancel_while_a_failed_call_tells_its_hooks_is_not_lost():
    log: list[str] = []
    llm, _ = fake_llm(Lost("gone"), middleware=[Hook("a", log), SlowHook("b", log)])
    call = asyncio.create_task(llm.complete("hi"))
    await asyncio.sleep(0.01)
    call.cancel()
    with pytest.raises(asyncio.CancelledError):
        await call
    assert log[2:] == ["b.closing", "a.on_error"]


async def test_a_time_limit_waits_for_the_hook():
    log: list[str] = []
    llm, _ = fake_llm(Reply(hold=asyncio.Event()), middleware=[SlowHook("a", log)])

    async def ask(_: StateSnapshot) -> Result:
        return Result(value=(await llm.complete("hi")).text)

    run = await Flow(Step(name="ask", fn=ask, policy=Policy(timeout=0.01))).run(State())
    assert run.error == "Step timed out"
    assert log == ["a.before", "a.closing", "a.closed"]


@pytest.mark.parametrize("kind", [Hook, AsyncHook])
async def test_a_failed_call_tells_all_in_reverse(kind: Callable[..., Any]):
    log: list[str] = []
    llm, _ = fake_llm(Lost("gone"), middleware=[kind("a", log), kind("b", log)])
    with pytest.raises(Lost):
        await llm.complete("hi")
    assert log == ["a.before", "b.before", "b.on_error", "a.on_error"]


@pytest.mark.parametrize("kind", [Hook, AsyncHook])
async def test_a_hook_that_fails_does_not_hide_the_calls_error(kind: Callable[..., Any]):
    log: list[str] = []
    chain = [kind("a", log), kind("b", log, fails="on_error")]
    llm, _ = fake_llm(Lost("gone"), middleware=chain)
    with pytest.raises(Lost):
        await llm.complete("hi")
    assert log == ["a.before", "b.before", "a.on_error"]


@pytest.mark.parametrize("kind", [Hook, AsyncHook])
async def test_a_cancelled_call_tells_them(kind: Callable[..., Any]):
    log: list[str] = []
    llm, provider = fake_llm(Reply(hold=asyncio.Event()), middleware=[kind("a", log)])
    call = asyncio.create_task(llm.complete("hi"))
    await provider.entered.wait()
    call.cancel()
    with pytest.raises(asyncio.CancelledError):
        await call
    assert log == ["a.before", "a.on_error"]


@pytest.mark.parametrize("kind", [Hook, AsyncHook])
async def test_an_abandoned_stream_tells_them(kind: Callable[..., Any]):
    log: list[str] = []
    llm, _ = fake_llm(Reply(chunks=["a", "b"]), middleware=[kind("a", log)])
    async with llm.stream("hi") as stream:
        async for _ in stream:
            break
    assert log == ["a.before", "a.on_error"]


@pytest.mark.parametrize("kind", [Hook, AsyncHook])
def test_the_sync_forms_tell_them(kind: Callable[..., Any]):
    log: list[str] = []
    llm, _ = fake_llm(Lost("gone"), middleware=[kind("a", log)])
    with pytest.raises(Lost):
        llm.complete_sync("hi")
    assert log == ["a.before", "a.on_error"]
    log.clear()
    waiting = Reply(chunks=["a", "b"], hold=asyncio.Event(), hold_after=1)
    llm, _ = fake_llm(waiting, middleware=[kind("a", log)])
    with llm.stream_sync("hi") as stream:
        for _ in stream:
            break
    assert log == ["a.before", "a.on_error"]


@pytest.mark.parametrize("kind", [Hook, AsyncHook])
async def test_a_call_the_fallback_answers_is_no_error(kind: Callable[..., Any]):
    log: list[str] = []
    backup, _ = fake_llm(middleware=[kind("backup", log)])
    llm, _ = fake_llm(Lost("gone"), middleware=[kind("a", log)], fallback=backup)
    await llm.complete("hi")
    assert log == ["a.before", "backup.before", "backup.after", "a.after"]


@pytest.mark.parametrize("kind", [Hook, AsyncHook])
async def test_a_hook_that_never_began_is_not_told(kind: Callable[..., Any]):
    log: list[str] = []
    chain = [kind("a", log), kind("b", log, fails="before"), kind("c", log)]
    llm, provider = fake_llm(middleware=chain)
    with pytest.raises(ValueError, match=r"b\.before"):
        await llm.complete("hi")
    assert log == ["a.before", "a.on_error"]
    assert provider.calls == 0


@pytest.mark.parametrize("kind", [Hook, AsyncHook])
async def test_a_hook_that_finished_is_not_told(kind: Callable[..., Any]):
    log: list[str] = []
    chain = [kind("a", log), kind("b", log, fails="after"), kind("c", log)]
    llm, _ = fake_llm(middleware=chain)
    with pytest.raises(ValueError, match=r"b\.after"):
        await llm.complete("hi")
    assert log == ["a.before", "b.before", "c.before", "c.after", "a.on_error"]


async def test_a_hook_cancelled_in_its_after_is_told():
    log: list[str] = []

    class Writes(Hook):
        async def aafter(self, request: Request, response: Response) -> Response:
            self._tell("writing")
            await asyncio.sleep(1)
            return response

    llm, _ = fake_llm(middleware=[Hook("a", log), Writes("b", log), Hook("c", log)])
    with pytest.raises(TimeoutError):
        async with asyncio.timeout(0.02):
            await llm.complete("hi")
    assert log[3:] == ["c.after", "b.writing", "b.on_error", "a.on_error"]


async def test_the_llms_own_list_is_never_touched():
    log: list[str] = []
    chain = [Hook("a", log), Hook("b", log)]
    llm, _ = fake_llm(middleware=chain)
    await asyncio.gather(*(llm.complete("hi") for _ in range(3)))
    assert llm._middleware == chain and len(log) == 12
