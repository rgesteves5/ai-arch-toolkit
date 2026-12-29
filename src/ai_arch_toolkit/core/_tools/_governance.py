"""Runtime governance for tool execution.

A small set of stateless *gates* run before a tool executes; each may block,
modify arguments, or request a dry run. The call-count budget is intentionally
*not* a gate — it is a stateful, concurrency-sensitive counter enforced
atomically at the commit step of the pipeline (see ``_executor``).
"""

from __future__ import annotations

import threading
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

from ai_arch_toolkit.core._redaction import RedactionPolicy, Redactor
from ai_arch_toolkit.core._response import ToolCall
from ai_arch_toolkit.core._tools._approval import (
    ApprovalHandler,
    approval_request_for,
    approval_request_for_sync,
    preview_for,
    preview_for_sync,
    resolve_approval,
    resolve_approval_sync,
)
from ai_arch_toolkit.core._tools._definition import ToolDefinition

# Why a call did not run, as a gate or the executor says it. The toolkit never writes "executed"
# (a call that ran has no outcome) nor "budget_exceeded" (a budget denial is raised, not returned):
# both are there for the gates of an app.
type GovernanceOutcome = Literal[
    "executed",
    "approval_denied",
    "dangerous_tool_blocked",
    "max_calls_exceeded",
    "dry_run",
    "budget_exceeded",
    "permission_denied",
]


def default_redactor() -> Redactor:
    """Return the default redactor used for audit metadata."""
    return Redactor(RedactionPolicy(trace_mode="redacted"))


# One for every budget, held for the time of a comparison: a lock in each would keep a group from
# being copied, and an event loop's does not hold between loops or threads.
_COUNTING = threading.Lock()


@dataclass(slots=True)
class RunState:
    """Per-run execution state: the call-count budget's counter.

    A ``ToolGroup`` creates one ``RunState`` per instance; reuse across runs
    requires :meth:`reset`.
    """

    executed: int = 0

    def reset(self) -> None:
        """Reset the call-count budget for a fresh run."""
        with _COUNTING:
            self.executed = 0

    def take(self, max_calls: int) -> bool:
        """Count one call against ``max_calls``; ``False``, counting nothing, once it is reached.
        Sync and async calls, from any thread or event loop, count on the same budget."""
        with _COUNTING:
            if self.executed >= max_calls:
                return False
            self.executed += 1
            return True


@dataclass(frozen=True, slots=True, kw_only=True)
class ExecutionContext:
    """Inputs available to a gate when deciding on a tool call."""

    definition: ToolDefinition
    tool_call: ToolCall


@dataclass(frozen=True, slots=True, kw_only=True)
class GateBlock:
    """A gate result that blocks execution with a structured failure."""

    error_type: GovernanceOutcome
    message: str
    safe_to_show: bool = True
    retryable: bool = False
    audit: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True, kw_only=True)
class GateModify:
    """A gate result that allows execution, possibly with modified arguments."""

    args: dict[str, Any]
    audit: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True, kw_only=True)
class GateDryRun:
    """A gate result that reports what would run without executing."""

    audit: dict[str, Any] = field(default_factory=dict)


type GateResult = GateBlock | GateModify | GateDryRun


@runtime_checkable
class ToolGate(Protocol):
    """A pre-execution governance gate.

    ``check`` / ``check_sync`` return ``None`` to pass through, or a
    :data:`GateResult` to short-circuit. Gates must be stateless so they are
    safe under concurrent execution.
    """

    def check_sync(self, ctx: ExecutionContext) -> GateResult | None: ...

    async def check(self, ctx: ExecutionContext) -> GateResult | None: ...


class DangerousToolGate:
    """Block tools whose name is marked dangerous unless explicitly allowed."""

    __slots__ = ("_allow", "_blocked")

    def __init__(self, *, blocked: Iterable[str], allow: bool = False) -> None:
        self._blocked = frozenset(blocked)
        self._allow = allow

    def check_sync(self, ctx: ExecutionContext) -> GateResult | None:
        if not self._allow and ctx.tool_call.name in self._blocked:
            return GateBlock(
                error_type="dangerous_tool_blocked",
                message=(
                    f"The tool {ctx.tool_call.name!r} did not run: it is marked dangerous, "
                    "and this run does not allow dangerous tools."
                ),
            )
        return None

    async def check(self, ctx: ExecutionContext) -> GateResult | None:
        return self.check_sync(ctx)


class DryRunGate:
    """Short-circuit every call as a dry run, recording the arguments in audit.

    For a tool with a preview hook, the audit also holds what the call would do,
    ``audit["preview"]``, as the approver would see it (see :func:`preview_for_sync`: the hook
    runs in a thread of its own, for ``PREVIEW_TIMEOUT_S`` at most). Nothing runs and nothing is
    metered.
    """

    __slots__ = ("_dry_run",)

    def __init__(self, *, dry_run: bool = True) -> None:
        self._dry_run = dry_run

    def check_sync(self, ctx: ExecutionContext) -> GateResult | None:
        if not self._dry_run:
            return None
        hooked = ctx.definition.preview is not None
        return _dry_run(ctx, preview_for_sync(ctx.tool_call, ctx.definition) if hooked else None)

    async def check(self, ctx: ExecutionContext) -> GateResult | None:
        if not self._dry_run:
            return None
        hooked = ctx.definition.preview is not None
        return _dry_run(ctx, await preview_for(ctx.tool_call, ctx.definition) if hooked else None)


def _dry_run(ctx: ExecutionContext, preview: str | None) -> GateDryRun:
    audit: dict[str, Any] = {"arguments": dict(ctx.tool_call.input)}
    if preview is not None:
        audit["preview"] = preview
    return GateDryRun(audit=audit)


class ApprovalGate:
    """Require human/external approval for tools whose policy demands it.

    No-ops for tools that do not require approval. Denies by default when no
    handler is configured. The request's ``preview`` is the tool's preview hook's, run in a
    thread of its own, or the call's arguments as JSON (see :func:`preview_for_sync`).
    """

    __slots__ = ("_handler",)

    def __init__(self, handler: ApprovalHandler | None = None) -> None:
        self._handler = handler

    def check_sync(self, ctx: ExecutionContext) -> GateResult | None:
        if not ctx.definition.policy.requires_approval:
            return None
        request = approval_request_for_sync(ctx.tool_call, ctx.definition)
        decision = resolve_approval_sync(request, self._handler)
        return self._outcome(ctx, request, decision)

    async def check(self, ctx: ExecutionContext) -> GateResult | None:
        if not ctx.definition.policy.requires_approval:
            return None
        request = await approval_request_for(ctx.tool_call, ctx.definition)
        decision = await resolve_approval(request, self._handler)
        return self._outcome(ctx, request, decision)

    @staticmethod
    def _outcome(ctx: ExecutionContext, request: Any, decision: Any) -> GateResult:
        audit = {"approval": {"request": request.to_dict(), "decision": decision.to_dict()}}
        if decision.denied:
            return GateBlock(
                error_type="approval_denied",
                message=f"Tool {ctx.tool_call.name!r} requires approval and was denied",
                audit=audit,
            )
        # An empty dict is a choice too: the reviewer approved a call without arguments.
        args = decision.modified_args
        return GateModify(
            args=dict(ctx.tool_call.input) if args is None else args,
            audit=audit,
        )
