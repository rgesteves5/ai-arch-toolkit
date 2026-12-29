"""ReasoningSpec — declarative description of how a single agent reasons."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from types import MappingProxyType
from typing import Any

from ai_arch_toolkit.core._policy import Policy
from ai_arch_toolkit.core._response import OutputSchema
from ai_arch_toolkit.core._retry import RetryConfig
from ai_arch_toolkit.core._trace import TRACE_CAPTURE_MODES, TraceCapture
from ai_arch_toolkit.toolkit.agents.flows._common import check_llm_kwargs

__all__ = ["ReasoningSpec"]


@dataclass(frozen=True, slots=True, kw_only=True)
class ReasoningSpec:
    """Declarative description of how one agent reasons.

    Carries only the reasoning structure — the named ``strategy``, system
    prompt, and limits — not the model or tools, which are runtime objects
    supplied to ``build_flow``. ``knobs`` holds strategy-specific options.
    ``trace_capture`` sets what the compiled flow's trace records (see ``Flow``).
    ``max_iterations`` limits the strategy's loop: in one that runs a loop inside a step
    (``plan_execute``, ``reflexion``), each step's or attempt's own, not the run's.

    ``knobs`` and ``llm_kwargs`` are copied and frozen at construction (read-only mappings): the
    caller's dicts stay theirs, and a built spec cannot change under a running agent. The copy is
    shallow; a nested value is still the caller's. ``llm_kwargs`` may not set what the strategy
    gives every call itself (``messages``, ``system``, ``tools``), whatever the strategy, a
    registered one too: the spec has its own ``system``, and the agent its own tools.
    """

    strategy: str = "react"
    system: str = ""
    max_iterations: int = 10
    knobs: Mapping[str, Any] = field(default_factory=dict)
    policy: Policy | None = None
    timeout: float | None = None
    trace_capture: TraceCapture = "keys"
    llm_kwargs: Mapping[str, Any] = field(default_factory=dict)
    output_schema: OutputSchema | type | None = None

    def __post_init__(self) -> None:
        if self.trace_capture not in TRACE_CAPTURE_MODES:
            msg = f"trace_capture must be 'keys', 'full' or 'none', got {self.trace_capture!r}"
            raise ValueError(msg)
        object.__setattr__(self, "knobs", MappingProxyType(dict(self.knobs)))
        object.__setattr__(self, "llm_kwargs", MappingProxyType(check_llm_kwargs(self.llm_kwargs)))

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> ReasoningSpec:
        """Build a spec from a plain mapping (e.g. parsed JSON/YAML/dict).

        ``policy`` may be a ``Policy`` or a mapping of its fields (``retry`` a mapping of
        ``RetryConfig`` fields); ``output_schema`` a class, an ``OutputSchema``, or a mapping with
        a ``schema``. A ``None`` (JSON's ``null``) is a field that is not set. Nothing is dropped
        silently: an unknown key, or a value that cannot be used, raises ``ValueError`` naming it.
        """
        unknown = sorted(set(data) - _SPEC_KEYS)
        if unknown:
            raise ValueError(
                f"unknown ReasoningSpec key(s) {unknown}; expected any of {sorted(_SPEC_KEYS)}"
            )
        given = {key: value for key, value in data.items() if value is not None}
        return cls(
            strategy=str(given.get("strategy", "react")),
            system=str(given.get("system", "")),
            max_iterations=_coerce_iterations(given.get("max_iterations", 10)),
            knobs=_coerce_mapping("knobs", given.get("knobs", {})),
            policy=_coerce_policy(given.get("policy")),
            timeout=_coerce_timeout(given.get("timeout")),
            trace_capture=given.get("trace_capture", "keys"),
            llm_kwargs=_coerce_mapping("llm_kwargs", given.get("llm_kwargs", {})),
            output_schema=_coerce_output_schema(given.get("output_schema")),
        )

    def __reduce__(self) -> tuple[Any, ...]:
        # The read-only mappings cannot be pickled or deep-copied: a copy is built from plain ones.
        values = {f.name: getattr(self, f.name) for f in fields(self)}
        values["knobs"], values["llm_kwargs"] = dict(self.knobs), dict(self.llm_kwargs)
        return _rebuild, (values,)


def _rebuild(values: dict[str, Any]) -> ReasoningSpec:
    return ReasoningSpec(**values)


_SPEC_KEYS = frozenset(
    {
        "strategy",
        "system",
        "max_iterations",
        "knobs",
        "policy",
        "timeout",
        "trace_capture",
        "llm_kwargs",
        "output_schema",
    }
)
# ``fallback`` is a Step: it has no mapping form, so it is set on a ``Policy`` in code.
_POLICY_KEYS = frozenset(f.name for f in fields(Policy)) - {"fallback"}


def _coerce_iterations(value: Any) -> int:
    try:
        iterations = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"max_iterations must be a whole number, got {value!r}") from exc
    if iterations < 1:
        raise ValueError(f"max_iterations must be at least 1, got {iterations}")
    return iterations


def _coerce_timeout(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"timeout must be a number of seconds, got {value!r}") from exc


def _coerce_mapping(name: str, value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping, got {type(value).__name__}")
    return dict(value)


def _coerce_policy(value: Any) -> Policy | None:
    if value is None or isinstance(value, Policy):
        return value
    if not isinstance(value, Mapping):
        raise ValueError(f"policy must be a Policy or a mapping, got {type(value).__name__}")
    unknown = sorted(set(value) - _POLICY_KEYS)
    if unknown:
        raise ValueError(
            f"unknown policy key(s) {unknown}; a mapping accepts {sorted(_POLICY_KEYS)}"
        )
    options = dict(value)
    retry = options.get("retry")
    if isinstance(retry, Mapping):
        try:
            options["retry"] = RetryConfig(**retry)
        except TypeError as exc:
            raise ValueError(f"policy retry: {exc}") from exc
    elif retry is not None and not isinstance(retry, RetryConfig):
        raise ValueError(f"policy retry must be a mapping, got {type(retry).__name__}")
    return Policy(**options)


def _coerce_output_schema(value: Any) -> OutputSchema | type | None:
    if value is None or isinstance(value, (OutputSchema, type)):
        return value
    if not isinstance(value, Mapping):
        raise ValueError(
            "output_schema must be a class, an OutputSchema or a mapping, "
            f"got {type(value).__name__}"
        )
    schema = value.get("schema")
    if not isinstance(schema, Mapping):
        raise ValueError("output_schema mapping needs a 'schema' mapping")
    # ``model_class`` is in ``dataclasses.asdict()`` of one, and means nothing outside the process.
    unknown = sorted(set(value) - {"name", "schema", "strict", "model_class"})
    if unknown:
        raise ValueError(f"unknown output_schema key(s) {unknown}")
    return OutputSchema(
        name=str(value.get("name", "output")),
        schema=dict(schema),
        strict=bool(value.get("strict", True)),
    )
