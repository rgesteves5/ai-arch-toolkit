"""Batch API types for bulk LLM requests."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ai_arch_toolkit.core._response import Response
from ai_arch_toolkit.core._tools import Tools


@dataclass(frozen=True, slots=True, kw_only=True)
class BatchRequest:
    """A single request in a batch submission.

    ``messages``, ``tools`` and the ``output_schema`` in ``kwargs`` take the forms
    ``LLM.complete()`` takes. ``kwargs`` holds the call's other options too (``max_tokens``,
    ``thinking``...).
    """

    messages: str | list[dict[str, Any]]
    system: str | None = None
    tools: Tools | None = None
    custom_id: str = ""
    kwargs: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True, kw_only=True)
class BatchResult:
    """Result of a single request in a batch."""

    custom_id: str
    response: Response | None = None
    error: str | None = None
