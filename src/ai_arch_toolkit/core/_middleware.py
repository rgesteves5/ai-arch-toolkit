"""Middleware protocol for request/response hooks."""

from __future__ import annotations

import asyncio
import dataclasses
import inspect
import logging
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from ai_arch_toolkit.core._images import ImageRequest
from ai_arch_toolkit.core._response import Response

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True, kw_only=True)
class Request:
    """Snapshot of an LLM request, passed to middleware hooks.

    ``image`` is set on an image generation (``LLM.generate_image``): the prompt and the input
    images are then the one user message, and ``kwargs`` stays empty.

    A hook that changes a request returns ``dataclasses.replace(request, ...)``, which keeps the
    fields it does not name. ``state`` is the hooks' own: what one notes there in ``before`` it
    finds in ``after``, and nothing of it is sent.
    """

    messages: list[dict[str, Any]]
    system: str | None
    tools: list[dict[str, Any]] | None
    model: str
    kwargs: dict[str, Any] = field(default_factory=dict)
    image: ImageRequest | None = None
    state: dict[str, Any] = field(default_factory=dict, compare=False)


@runtime_checkable
class Middleware(Protocol):
    """Protocol for request/response middleware.

    Implement ``before`` and ``after`` for sync hooks. Optionally add
    ``abefore`` / ``aafter`` for async hooks (detected via hasattr), which take
    precedence. Every call (``complete()``, streams, and their sync wrappers)
    runs the hooks through the async runners, which fall back to the sync ones.
    ``after`` runs for a call that answers; an optional ``on_error(request, error)``, plain or
    async, for one that fails or is abandoned after its ``before``.
    """

    def before(self, request: Request) -> Request:
        """Modify or inspect the request before it reaches the provider."""
        ...

    def after(self, request: Request, response: Response) -> Response:
        """Modify or inspect the response before it's returned to the caller."""
        ...


async def _run_abefore(middleware: list[Any], request: Request) -> Request:
    """Run async ``abefore`` hooks, falling back to sync ``before``."""
    for mw in middleware:
        logger.debug("middleware abefore: %s", type(mw).__name__)
        if hasattr(mw, "abefore"):
            rewritten = await mw.abefore(request)
        else:
            rewritten = mw.before(request)
        request = _kept(request, rewritten)
    return request


def _kept(request: Request, rewritten: Request) -> Request:
    """``rewritten`` with what a hook that builds a new ``Request`` field by field leaves out: the
    image generation (the call would go out as a chat) and the hooks' state."""
    image = rewritten.image or request.image
    if rewritten.state is request.state and rewritten.image is image:
        return rewritten
    request.state.update(rewritten.state)
    return dataclasses.replace(rewritten, image=image, state=request.state)


async def _run_on_error(middleware: list[Any], request: Request, error: BaseException) -> None:
    """Tell each middleware that has an ``on_error``, plain or async, that the call failed; one
    that raises is logged, and the call's own error stands. A cancellation that cuts one short is
    raised once the others are told."""
    cut: asyncio.CancelledError | None = None
    for mw in reversed(middleware):
        try:
            await _tell(mw, request, error)
        except asyncio.CancelledError as cancelled:
            cut = cancelled
        except Exception:
            logger.exception("middleware on_error: %s", type(mw).__name__)
    if cut is not None:
        raise cut


async def _tell(middleware: Any, request: Request, error: BaseException) -> None:
    hook = getattr(middleware, "on_error", None)
    told = hook(request, error) if hook is not None else None
    if inspect.isawaitable(told):
        await told


async def _run_aafter(middleware: list[Any], request: Request, response: Response) -> Response:
    """Run async ``aafter`` hooks in reverse, falling back to sync ``after``."""
    for mw in reversed(middleware):
        logger.debug("middleware aafter: %s", type(mw).__name__)
        if hasattr(mw, "aafter"):
            response = await mw.aafter(request, response)
        else:
            response = mw.after(request, response)
    return response
