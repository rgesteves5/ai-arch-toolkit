"""The request a charge site submits to the meter (the operation handle comes with the store)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

from ai_arch_toolkit.core._exceptions import Delivery

if TYPE_CHECKING:
    from ai_arch_toolkit.core._metering._cost import Cost
    from ai_arch_toolkit.core._metering._store import MeterStore
    from ai_arch_toolkit.core._response import Usage

__all__ = ["MeterOperation", "OperationRequest"]


@dataclass(frozen=True, slots=True, kw_only=True)
class OperationRequest:
    """Pure FACTS about an operation, built by ``core`` *after* middleware ``before``.

    Carries no estimates and no heuristics — the controller's injected estimator
    turns these into a token/cost estimate at admit time, so estimation opinion
    stays in ``toolkit``. ``metadata`` is low-cardinality scalars only (never raw
    prompts/secrets/PII); the store redacts before persist/emit.
    """

    kind: Literal["llm", "tool", "custom"]
    parent_span_id: str
    count: int = 1
    mode: Literal["complete", "stream"] | None = None
    model: str | None = None
    provider: str | None = None
    # The output limit the request carries; None for one without a limit (``unlimited_output``),
    # and for an image generation whose model bills nothing beside its images.
    declared_max_output_tokens: int | None = None
    declared_images: int = 0  # the images an image generation asks for (0 for any other call)
    declared_image_tokens: int | None = None  # the most image output tokens one of them costs
    content_size_hint: int | None = None
    non_text_parts: int = 0
    has_server_tools: bool = False
    metadata: Mapping[str, str | int | float | bool] = field(default_factory=dict)

    @property
    def unlimited_output(self) -> bool:
        """Whether it is a model's answer whose request limits no output: nothing bounds its
        cost, unless the model's output is free."""
        return (
            self.kind == "llm"
            and self.declared_max_output_tokens is None
            and not self.declared_images
        )

    def __post_init__(self) -> None:
        # llm/tool ops always consume exactly their call count; custom ops never touch
        # the call caps (count must be 0) — so an LLM call can't be laundered as count=0.
        if self.kind in ("llm", "tool"):
            if self.count < 1:
                raise ValueError(f"a {self.kind} operation requires count >= 1, got {self.count}")
        elif self.count != 0:
            raise ValueError(f"a custom operation must have count == 0, got {self.count}")
        if self.mode is not None and self.kind != "llm":
            raise ValueError("mode is only valid for kind='llm'")


class MeterOperation:
    """A thin handle to one in-flight operation; delegates to the store by ``op_id``.

    Lifecycle: :meth:`mark_started` commits the call count, then :meth:`settle`
    records actuals on success (:meth:`settle_unmeasured` when the cost was not reported) or
    :meth:`fail` keeps the count on error.
    :meth:`abort` fully releases an operation that never started. The only local
    state is the :attr:`abandoned` latch (a stream that quit before draining).
    """

    __slots__ = ("_abandoned", "_op_id", "_store")

    def __init__(self, store: MeterStore, op_id: str) -> None:
        self._store = store
        self._op_id = op_id
        self._abandoned = False

    @property
    def op_id(self) -> str:
        """This operation's unique id within the run."""
        return self._op_id

    @property
    def abandoned(self) -> bool:
        """True once :meth:`mark_abandoned` ran — the stream quit before it fully drained."""
        return self._abandoned

    def mark_abandoned(self) -> None:
        """Latch that a stream was abandoned before full drain, so its settling finalizer skips
        :meth:`settle`. The consumer's early exit :meth:`fail`\\ s the op (unknown cost — a partial
        stream's usage is unreliable); without this latch the finalizer would then replay a settle
        over the failed op and the store would log a spurious ``keeping the first outcome``."""
        self._abandoned = True

    def mark_started(self) -> None:
        """Commit the call count — the operation reached the provider/tool."""
        self._store.mark_started(self._op_id)

    def settle(self, *, usage: Usage, cost: Cost) -> None:
        """Record the actual usage and cost (idempotent; ``cost`` must not be estimated)."""
        self._store.settle(self._op_id, usage=usage, cost=cost)

    def settle_unmeasured(self, *, usage: Usage, reason: str) -> None:
        """Record a result delivered without its cost: the provider reported no usage (D67).

        The meter settles it as unknown, bounded as a failure that may have been billed is (the
        strict hold, or else the worst case of the operation's facts, D49), and counts it in
        :attr:`MeterSnapshot.unmeasured_delivery_count`. Idempotent like :meth:`settle`.
        """
        self._store.settle_unmeasured(self._op_id, usage=usage, reason=reason)

    def fail(
        self, disposition: Delivery, *, usage: Usage | None = None, cost: Cost | None = None
    ) -> None:
        """Keep the started count; free unbilled work or bound indeterminate spend.

        ``usage`` and ``cost`` are the actuals of a failure the provider reported usage for;
        they replace the cost the disposition would give.
        """
        self._store.fail(self._op_id, disposition, usage=usage, cost=cost)

    def abort(self) -> None:
        """A never-started operation is fully released (no count)."""
        self._store.abort(self._op_id)
