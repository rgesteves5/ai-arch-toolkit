"""Trace — execution history for debugging and analysis."""

from __future__ import annotations

import copy
import dataclasses
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

from ai_arch_toolkit.core._metering._admission import MeterSnapshot
from ai_arch_toolkit.core._redaction import RedactionPolicy, Redactor, TraceMode
from ai_arch_toolkit.core._response import Usage

type PolicyDecision = Literal[
    "retry",
    "fallback",
    "timeout",
    "budget_exceeded",
    "cost_exceeded",
    "low_confidence",
    "escalate",
    "halt",
]

type DependencyOutcome = Literal["failed", "skipped"]
"""How a dependency that kept a step from running ended (``StepTrace.blocked_by``)."""

type TraceCapture = Literal["keys", "full", "none"]
"""What a trace records of the state a step reads and the result it returns.

* ``"keys"`` (the default) records key names: ``StepTrace.input_keys`` per state layer and
  ``StepTrace.output_keys`` for the artifacts. ``output_result`` keeps the step's value, usage,
  cost, confidence, error and duration, but not the artifacts. The trace grows linearly with the
  steps, however much state they carry.
* ``"full"`` also records the values, deep-copied when the step starts (inputs) and ends
  (outputs), so a later in-place mutation cannot rewrite an earlier record. ``world`` holds shared
  resources and is kept by reference, as in ``State.fork``; a value that cannot be deep-copied is
  kept by reference too. Expect memory and serialization cost to grow with the state size times
  the number of steps.
* ``"none"`` records neither: only the step's metadata (name, timing, usage, cost, decisions,
  error, children).

``Trace.initial_state`` is recorded once per run, with values copied like ``"full"``, unless
the mode is ``"none"``.
"""

TRACE_CAPTURE_MODES: frozenset[str] = frozenset({"keys", "full", "none"})


@dataclass(frozen=True, slots=True, kw_only=True)
class StepTrace:
    """Execution record for a single Step.

    ``cost`` and ``usage`` are what the step's ``Result`` reported. ``metered`` is what the meter
    measured in the step's own span: its LLM and tool calls, its retries, its fallback and the
    flows it ran, also up to the moment a run cut it short. It is ``None`` for a step that ran in
    no span: a skipped one, or one executed with no meter bound.
    ``blocked_by`` names the dependencies that kept a skipped step from running, each with how it
    ended; it is empty when the step's own ``when`` skipped it.
    """

    name: str
    input_state: dict[str, Any] = field(default_factory=dict)
    output_result: dict[str, Any] = field(default_factory=dict)
    input_keys: dict[str, tuple[str, ...]] = field(default_factory=dict)
    output_keys: tuple[str, ...] = ()
    duration: float = 0.0
    cost: float = 0.0
    confidence: float | None = None
    usage: Usage = field(default_factory=Usage)
    metered: MeterSnapshot | None = None
    attempts: int = 1
    policy_decisions: tuple[PolicyDecision, ...] = ()
    error: str | None = None
    skipped: bool = False
    skip_reason: str | None = None
    blocked_by: dict[str, DependencyOutcome] = field(default_factory=dict)
    children: tuple[StepTrace, ...] = ()
    started_at: float = 0.0

    def to_dict(
        self,
        *,
        trace_mode: TraceMode = "redacted",
        redactor: Redactor | None = None,
    ) -> dict[str, Any]:
        active_redactor = redactor or Redactor(RedactionPolicy(trace_mode=trace_mode))
        if trace_mode == "metadata_only":
            input_state: dict[str, Any] = {}
            output_result: dict[str, Any] = {}
            error = active_redactor.redact_text(self.error) if self.error else None
        else:
            input_state = active_redactor.redact(self.input_state)
            output_result = active_redactor.redact(self.output_result)
            error = active_redactor.redact_text(self.error) if self.error else None
        return {
            "name": self.name,
            "input_state": input_state,
            "output_result": output_result,
            "input_keys": {layer: list(keys) for layer, keys in self.input_keys.items()},
            "output_keys": list(self.output_keys),
            "duration": self.duration,
            "cost": self.cost,
            "confidence": self.confidence,
            "usage": dataclasses.asdict(self.usage),
            "metered": self.metered.to_dict() if self.metered is not None else None,
            "attempts": self.attempts,
            "policy_decisions": list(self.policy_decisions),
            "error": error,
            "skipped": self.skipped,
            "skip_reason": active_redactor.redact_text(self.skip_reason)
            if self.skip_reason
            else None,
            "blocked_by": dict(self.blocked_by),
            "children": [
                c.to_dict(trace_mode=trace_mode, redactor=active_redactor) for c in self.children
            ],
            "started_at": self.started_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> StepTrace:
        usage_data = data.get("usage", {})
        return cls(
            name=data["name"],
            input_state=data.get("input_state", {}),
            output_result=data.get("output_result", {}),
            input_keys={
                layer: tuple(keys) for layer, keys in (data.get("input_keys") or {}).items()
            },
            output_keys=tuple(data.get("output_keys") or ()),
            duration=data.get("duration", 0.0),
            cost=data.get("cost", 0.0),
            confidence=data.get("confidence"),
            usage=Usage(**usage_data) if usage_data else Usage(),
            metered=MeterSnapshot.from_dict(metered) if (metered := data.get("metered")) else None,
            attempts=data.get("attempts", 1),
            policy_decisions=tuple(data.get("policy_decisions", ())),
            error=data.get("error"),
            skipped=data.get("skipped", False),
            skip_reason=data.get("skip_reason"),
            blocked_by=dict(data.get("blocked_by") or {}),
            children=tuple(StepTrace.from_dict(c) for c in data.get("children", ())),
            started_at=data.get("started_at", 0.0),
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class Trace:
    """Execution record for a complete Flow."""

    flow_name: str
    steps: tuple[StepTrace, ...] = ()
    initial_state: dict[str, dict[str, Any]] = field(default_factory=dict)
    duration: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    # --- Navigation ---

    def step(self, name: str) -> StepTrace | None:
        """Find a StepTrace by name, searching recursively."""
        return self._find(name, self.steps)

    def flow(self, name: str) -> StepTrace | None:
        """Find a nested flow trace by name (steps with children)."""
        for st in self._iter_all(self.steps):
            if st.name == name and st.children:
                return st
        return None

    # --- Aggregates ---

    @property
    def total_cost(self) -> float:
        return sum(st.cost for st in self._iter_all(self.steps))

    @property
    def total_duration(self) -> float:
        return self.duration

    @property
    def confidence(self) -> float | None:
        """Minimum confidence across all non-skipped steps, every pass of a loop included."""
        values = [
            st.confidence
            for st in self._iter_all(self.steps)
            if st.confidence is not None and not st.skipped
        ]
        return min(values) if values else None

    @property
    def total_usage(self) -> Usage:
        return sum((st.usage for st in self._iter_all(self.steps)), Usage())

    # --- Serialization ---

    def to_dict(
        self,
        *,
        trace_mode: TraceMode = "redacted",
        redactor: Redactor | None = None,
    ) -> dict[str, Any]:
        active_redactor = redactor or Redactor(RedactionPolicy(trace_mode=trace_mode))
        initial_state = (
            {} if trace_mode == "metadata_only" else active_redactor.redact(self.initial_state)
        )
        return {
            "flow_name": self.flow_name,
            "trace_mode": trace_mode,
            "steps": [
                s.to_dict(trace_mode=trace_mode, redactor=active_redactor) for s in self.steps
            ],
            "initial_state": initial_state,
            "duration": self.duration,
            "metadata": active_redactor.redact(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Trace:
        return cls(
            flow_name=data["flow_name"],
            steps=tuple(StepTrace.from_dict(s) for s in data.get("steps", ())),
            initial_state=data.get("initial_state", {}),
            duration=data.get("duration", 0.0),
            metadata=data.get("metadata", {}),
        )

    # --- Internal ---

    @staticmethod
    def _find(name: str, steps: tuple[StepTrace, ...]) -> StepTrace | None:
        for st in steps:
            if st.name == name:
                return st
            found = Trace._find(name, st.children)
            if found is not None:
                return found
        return None

    @staticmethod
    def _iter_all(steps: tuple[StepTrace, ...]) -> list[StepTrace]:
        """Flatten all step traces including children."""
        result: list[StepTrace] = []
        for st in steps:
            result.append(st)
            result.extend(Trace._iter_all(st.children))
        return result


# --- Capture ---


def capture_state(
    layers: Mapping[str, Mapping[str, Any]], capture: TraceCapture
) -> tuple[dict[str, dict[str, Any]], dict[str, tuple[str, ...]]]:
    """``(input_state, input_keys)`` to record for state ``layers`` under ``capture``.

    Layers with no keys are left out of ``input_keys``. See :data:`TraceCapture`.
    """
    if capture == "none":
        return {}, {}
    keys = {layer: tuple(values) for layer, values in layers.items() if values}
    if capture == "keys":
        return {}, keys
    return copy_state(layers), keys


def capture_result(
    result: Mapping[str, Any], capture: TraceCapture
) -> tuple[dict[str, Any], tuple[str, ...]]:
    """``(output_result, output_keys)`` to record for a serialized step result.

    ``result`` is ``Result.to_dict()``. See :data:`TraceCapture`.
    """
    if capture == "none":
        return {}, ()
    artifacts: Mapping[str, Any] = result.get("artifacts") or {}
    keys = tuple(artifacts)
    recorded = {name: value for name, value in result.items() if name != "artifacts"}
    if capture == "full":
        recorded = {name: _copy_value(value) for name, value in recorded.items()}
        recorded["artifacts"] = {name: _copy_value(value) for name, value in artifacts.items()}
    return recorded, keys


def copy_state(layers: Mapping[str, Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Copy state layers for a trace: values deep-copied, ``world`` kept by reference."""
    return {
        layer: dict(values)
        if layer == "world"
        else {key: _copy_value(value) for key, value in values.items()}
        for layer, values in layers.items()
    }


def _copy_value(value: Any) -> Any:
    """A deep copy of ``value``, or ``value`` itself when it can't be copied (a lock, a client)."""
    try:
        return copy.deepcopy(value)
    except Exception:
        return value
