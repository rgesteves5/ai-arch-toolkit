"""Step — the unit of work, and Result — its output."""

from __future__ import annotations

import dataclasses
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from ai_arch_toolkit.core._response import Usage
from ai_arch_toolkit.core._state import StateSnapshot

if TYPE_CHECKING:
    from ai_arch_toolkit.core._policy import Policy

type StepFn = Callable[[StateSnapshot], Awaitable[Result]]


@dataclass(frozen=True, slots=True, kw_only=True)
class Result:
    """Output of a Step execution.

    ``cost`` is what the step paid, in USD, that the meter does not see: an external service, never
    a model call. A ``Policy(max_cost=...)`` adds it to what the meter measured, whether the step
    succeeds or fails. The error of a step that passed its limit carries the whole spend instead.
    """

    value: Any = None
    artifacts: dict[str, Any] = field(default_factory=dict)
    usage: Usage = field(default_factory=Usage)
    cost: float = 0.0
    confidence: float | None = None
    error: str | None = None
    duration: float = 0.0

    @property
    def is_ok(self) -> bool:
        return self.error is None

    @property
    def is_error(self) -> bool:
        return self.error is not None

    def to_dict(self) -> dict[str, Any]:
        return {
            "value": self.value,
            "artifacts": dict(self.artifacts),
            "usage": dataclasses.asdict(self.usage),
            "cost": self.cost,
            "confidence": self.confidence,
            "error": self.error,
            "duration": self.duration,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Result:
        usage_data = data.get("usage", {})
        return cls(
            value=data.get("value"),
            artifacts=data.get("artifacts", {}),
            usage=Usage(**usage_data) if usage_data else Usage(),
            cost=data.get("cost", 0.0),
            confidence=data.get("confidence"),
            error=data.get("error"),
            duration=data.get("duration", 0.0),
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class Step:
    """A named unit of work with optional policy and scope."""

    name: str
    fn: StepFn
    policy: Policy | None = None
    scope: Any = None
    fallback: Step | None = None

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("Step name must be non-empty")
