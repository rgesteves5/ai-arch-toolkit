"""ModerationMiddleware — adapter that plugs a Moderator into the LLM middleware chain."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Literal

from ai_arch_toolkit.core._content import DocumentPart, ImagePart
from ai_arch_toolkit.core._exceptions import RequestError
from ai_arch_toolkit.core._middleware import Request
from ai_arch_toolkit.core._moderation import ModerationError, ModerationResult
from ai_arch_toolkit.core._parts import (
    content_parts,
    media_bytes,
    media_type,
    part_text,
    web_url,
)
from ai_arch_toolkit.core._response import Response
from ai_arch_toolkit.toolkit._turns import is_turn_note

if TYPE_CHECKING:
    from ai_arch_toolkit.core._moderation import Moderator

logger = logging.getLogger(__name__)

_REMEMBERED = 1_000  # user messages a middleware keeps as screened


class ModerationMiddleware:
    """Middleware that moderates LLM input, output, or both.

    Runs moderation checks via the ``Moderator`` protocol. Input moderation
    runs in ``abefore`` (before the LLM call); output moderation runs in
    ``aafter`` (after the response is finalized).

    Input moderation runs before the provider is called, for ``complete()`` and
    streams alike. For streams, output moderation runs once the stream has been
    fully consumed, so streamed text is seen before the output check completes.

    The input is the latest user message; in a tool loop, whose every turn sends it again, it is
    screened once. The loop's own notes ("this is your last turn") are passed over: the message
    before them is the person's. ``tool_results=True`` also screens what each turn's tools
    returned, before the model reads it.

    Example::

        mod = OpenAIModerator()
        mw = ModerationMiddleware(input=mod, on_flagged="raise")
        llm = LLM("claude-sonnet-5", middleware=[mw])
    """

    __slots__ = ("_input", "_on_flagged", "_output", "_screened", "_tool_results")

    def __init__(
        self,
        *,
        input: Moderator | None = None,
        output: Moderator | None = None,
        on_flagged: Literal["raise", "warn"] = "raise",
        tool_results: bool = False,
    ) -> None:
        if input is None and output is None:
            raise ValueError("At least one of 'input' or 'output' must be provided")
        self._input = input
        self._output = output
        self._on_flagged = on_flagged
        self._tool_results = tool_results
        self._screened: dict[str, None] = {}

    def before(self, request: Request) -> Request:
        """Sync no-op (protocol conformance)."""
        return request

    def after(self, request: Request, response: Response) -> Response:
        """Sync no-op (protocol conformance)."""
        return response

    async def abefore(self, request: Request) -> Request:
        """Moderate user input before the LLM call."""
        if self._input is None:
            return request
        text = self._unscreened(request.messages)
        if text:
            self._act("Input", await self._input.moderate(text))
            self._remember(request.messages)
        return request

    async def aafter(self, request: Request, response: Response) -> Response:
        """Moderate LLM output after the response is finalized."""
        if self._output is None:
            return response
        text = response.text
        if not text:
            return response
        self._act("Output", await self._output.moderate(text))
        return response

    def _act(self, what: str, result: ModerationResult) -> None:
        if not result.flagged:
            return
        if self._on_flagged == "raise":
            raise ModerationError(result.categories, result.explanation)
        logger.warning(
            "%s flagged: categories=%s explanation=%s",
            what,
            result.categories,
            result.explanation,
        )

    def _unscreened(self, messages: list[dict[str, Any]]) -> str:
        """The latest user message, unless an earlier turn of its tool loop screened it, and with
        ``tool_results`` the results the model has yet to read."""
        texts: list[str] = []
        answered = False
        for message in reversed(messages):
            role = message.get("role")
            if _asks(message):
                text = _written(message.get("content"))
                if not (answered and text in self._screened):
                    texts.append(text)
                break
            if role == "assistant":
                answered = True
            elif role == "tool" and self._tool_results and not answered:
                texts.append(_written(message.get("content")))
        return "\n\n".join(text for text in reversed(texts) if text)

    def _remember(self, messages: list[dict[str, Any]]) -> None:
        """Keep the last user messages that went through, so a tool loop asks about each once."""
        for message in reversed(messages):
            if _asks(message):
                self._screened[_written(message.get("content"))] = None
                break
        while len(self._screened) > _REMEMBERED:
            self._screened.pop(next(iter(self._screened)), None)


def _asks(message: dict[str, Any]) -> bool:
    """Whether a person wrote the message: a tool loop's own notes are user messages too."""
    return message.get("role") == "user" and not is_turn_note(message.get("content"))


def _written(content: Any) -> str:
    """The text a person or a tool wrote in a message: its text parts and its text documents.
    An image, a PDF or another provider's block holds none to screen."""
    parts = content_parts(content)
    if isinstance(parts, str):
        return parts
    return " ".join(text for part in parts if (text := _part_text(part)))


def _part_text(part: Any) -> str:
    if isinstance(part, DocumentPart):
        if web_url(part) is not None or not media_type(part).startswith("text/"):
            return ""
        return media_bytes(part).decode("utf-8", "replace")
    if isinstance(part, ImagePart):
        return ""
    try:
        return part_text(part)
    except RequestError:  # the adapter refuses it, or knows it
        return ""
