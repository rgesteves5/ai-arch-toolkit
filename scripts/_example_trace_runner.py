#!/usr/bin/env python3
"""Execute one example file with every LLM call traced.

A middleware added to each ``LLM`` the example builds prints where a call starts and ends, what
was asked and what came back; batch calls, which run no middleware, are wrapped. It is intended
to be called by ``scripts/run_examples.py``, which reads the markers.
"""

from __future__ import annotations

import argparse
import functools
import runpy
import time
from itertools import count
from pathlib import Path
from typing import Any

from ai_arch_toolkit import LLM, Request, Response

_IDS = count(1)
_ENDED = {"END": 0, "FAIL": 0}
_CALL = "example_trace"  # what the tracer notes of a call in ``Request.state``


def _print_trace(message: str) -> None:
    print(f"[TRACE] {message}")


def _print_block(call_id: str, label: str, text: str) -> None:
    _print_trace(f"[CALL {call_id}] {label}_BEGIN chars={len(text)}")
    print(text or "<empty>")
    _print_trace(f"[CALL {call_id}] {label}_END")


def _start(name: str, summary: str) -> tuple[str, str, float]:
    call_id = f"{next(_IDS):03d}"
    _print_trace(f"[CALL {call_id}] START {name} {summary}")
    return call_id, name, time.monotonic()


def _end(call: tuple[str, str, float], outcome: str, summary: str) -> None:
    call_id, name, started = call
    _ENDED[outcome] += 1
    duration = time.monotonic() - started
    _print_trace(f"[CALL {call_id}] {outcome}  {name} duration={duration:.3f}s {summary}")


class _Tracer:
    """Prints each call's request and answer."""

    def before(self, request: Request) -> Request:
        name = "generate_image" if request.image is not None else "call"
        summary = f"model={request.model} messages={len(request.messages)}"
        request.state[_CALL] = _start(name, f"{summary} tools={len(request.tools or ())}")
        return request

    def after(self, request: Request, response: Response) -> Response:
        call = request.state[_CALL]
        _print_block(call[0], "RESPONSE_TEXT", response.text)
        if response.thinking:
            thinking = "\n".join(block.text for block in response.thinking)
            _print_block(call[0], "RESPONSE_THINKING", thinking)
        for tool_call in response.tool_calls:
            _print_trace(
                f"[CALL {call[0]}] RESPONSE_TOOL_CALL id={tool_call.id} name={tool_call.name} "
                f"input={tool_call.input}"
            )
        _end(call, "END", f"stop_reason={response.stop_reason or 'n/a'} cost={response.cost}")
        return response

    def on_error(self, request: Request, error: BaseException) -> None:
        if (call := request.state.get(_CALL)) is not None:
            _end(call, "FAIL", f"error={type(error).__name__}: {error}")


def _wrap_batch_call(name: str) -> None:
    original = getattr(LLM, name)

    @functools.wraps(original)
    async def wrapped(self: LLM, *args: Any, **kwargs: Any) -> Any:
        call = _start(name, f"llm={self!r}")
        try:
            result = await original(self, *args, **kwargs)
        except Exception as exc:
            _end(call, "FAIL", f"error={type(exc).__name__}: {exc}")
            raise
        size = f"items={len(result)}" if isinstance(result, list) else f"result={result}"
        _end(call, "END", size)
        return result

    setattr(LLM, name, wrapped)


def _install_tracing() -> None:
    build = LLM.__init__

    @functools.wraps(build)
    def traced(self: LLM, *args: Any, middleware: list[Any] | None = None, **kwargs: Any) -> None:
        # Last, so that it sees the request the provider gets and the answer it gave.
        build(self, *args, middleware=[*(middleware or ()), _Tracer()], **kwargs)

    LLM.__init__ = traced
    for name in ("batch_submit", "batch_status", "batch_results"):
        _wrap_batch_call(name)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run one example with ai-arch call tracing enabled."
    )
    parser.add_argument("example", type=Path, help="Path to the example script to execute.")
    return parser.parse_args()


def main() -> int:
    example_path = _parse_args().example.resolve()
    if not example_path.exists():
        raise FileNotFoundError(f"Example not found: {example_path}")

    _print_trace(f"Executing example: {example_path}")
    _install_tracing()
    try:
        runpy.run_path(str(example_path), run_name="__main__")
        _print_trace("Example execution completed.")
    finally:
        _print_trace(
            f"CALL_SUMMARY total_calls={next(_IDS) - 1} completed_calls={_ENDED['END']} "
            f"failed_calls={_ENDED['FAIL']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
