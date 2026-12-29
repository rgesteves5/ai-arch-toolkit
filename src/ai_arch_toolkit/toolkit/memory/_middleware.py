"""MemoryMiddleware — auto inject relevant memories and record interactions."""

from __future__ import annotations

import dataclasses
from collections.abc import Awaitable, Callable, Sequence
from typing import Any

from ai_arch_toolkit.core._content import CachePart
from ai_arch_toolkit.core._middleware import Request
from ai_arch_toolkit.core._response import Response
from ai_arch_toolkit.toolkit._turns import is_last_turn_note, is_turn_note
from ai_arch_toolkit.toolkit.memory._types import SearchResult

# The questions whose memories are kept for the turns that follow: many times those in progress.
_REMEMBERED = 1_000

type FindFn = Callable[..., Awaitable[Sequence[SearchResult]]]
type RecordFn = Callable[[dict[str, Any]], Awaitable[Any]]


class MemoryMiddleware:
    """Middleware that auto-injects relevant memories and records interactions.

    Both are done once per question, not per call: the turns of a tool loop get the memories found
    for its question, so the system prompt stays the same from one to the next, and what is
    recorded is the answer, not the turns that called tools. The loop's own notes ("this is your
    last turn") are not questions.

    Wiring example::

        mw = MemoryMiddleware(
            find=similarity_view.find,
            record=temporal_view.append,
        )
        llm = LLM("claude-sonnet-5", middleware=[mw])
    """

    __slots__ = ("_find", "_found", "_header", "_k", "_record")

    def __init__(
        self,
        find: FindFn,
        record: RecordFn,
        *,
        k: int = 3,
        header: str = "Relevant memories:",
    ) -> None:
        self._find = find
        self._record = record
        self._k = k
        self._header = header
        self._found: dict[tuple[int, str], str] = {}  # each question's memories, as injected

    def before(self, request: Request) -> Request:
        """Sync no-op (protocol conformance)."""
        return request

    def after(self, request: Request, response: Response) -> Response:
        """Sync no-op (protocol conformance)."""
        return response

    async def abefore(self, request: Request) -> Request:
        """Inject relevant memories into the system prompt; an image generation takes none."""
        if request.image is not None:
            return request
        query = _extract_query(request)
        if not query:
            return request
        asked = _last_question(request.messages)
        memories = self._found.get((asked, query)) if asked < len(request.messages) - 1 else None
        if memories is None:
            memories = _listed(self._header, await self._find(query, k=self._k))
            self._found[asked, query] = memories
            while len(self._found) > _REMEMBERED:
                oldest, *_ = tuple(self._found)  # a copy: another thread may write to it
                self._found.pop(oldest, None)
        if not memories:
            return request
        # Prepend to system prompt
        system = f"{memories}\n\n{request.system}" if request.system else memories
        return dataclasses.replace(request, system=system)

    async def aafter(self, request: Request, response: Response) -> Response:
        """Record the interaction as a memory node; a turn that calls tools, unless it is the
        loop's last, or an image generation, is none."""
        if request.image is not None or (response.tool_calls and not _is_last_turn(request)):
            return response
        query = _extract_query(request)
        summary = response.text[:200] if response.text else ""
        if query or summary:
            await self._record(
                {
                    "query": query,
                    "response_summary": summary,
                }
            )
        return response


def _extract_query(request: Request) -> str:
    """The text of the latest user message, the search query.

    A message of parts (``user([text, image(...)])``) gives the text of its text parts — plain
    strings, ``cache()`` parts and ``{"text": ...}`` dicts — and leaves out its images and
    documents (G-38).
    """
    asked = _last_question(request.messages)
    content = request.messages[asked].get("content", "") if asked >= 0 else ""
    if isinstance(content, str):
        return content
    if isinstance(content, list | tuple):
        texts = (_part_text(part) for part in content)
        return " ".join(text for text in texts if text)
    return ""


def _last_question(messages: Sequence[dict[str, Any]]) -> int:
    """Where the latest user message is, a tool loop's own notes apart; -1 without one."""
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if message.get("role") == "user" and not is_turn_note(message.get("content")):
            return index
    return -1


def _is_last_turn(request: Request) -> bool:
    return bool(request.messages) and is_last_turn_note(request.messages[-1].get("content"))


def _listed(header: str, results: Sequence[SearchResult]) -> str:
    """The memories under ``header``, a line each: a line break in one, which a person may have
    written, cannot start a line of the system prompt's own. Empty without any."""
    lines: list[str] = []
    for r in results:
        words = [w for v in r.node.content.values() if isinstance(v, str) for w in v.split()]
        if words:
            lines.append(f"- {' '.join(words)}")
    return "\n".join([header, *lines]) if lines else ""


def _part_text(part: object) -> str:
    if isinstance(part, str):
        return part
    if isinstance(part, CachePart):
        return part.content
    if isinstance(part, dict):
        text = part.get("text")
        return text if isinstance(text, str) else ""
    return ""  # an image, a document
