"""Tool execution pipeline — one path, structured ``ToolResult`` everywhere."""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextvars
import functools
import inspect
import logging
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any

from ai_arch_toolkit.core._exceptions import error_text
from ai_arch_toolkit.core._metering._admission import AdmissionDenied
from ai_arch_toolkit.core._metering._cost import Cost
from ai_arch_toolkit.core._metering._money import Money
from ai_arch_toolkit.core._metering._operation import MeterOperation, OperationRequest
from ai_arch_toolkit.core._metering._scope import current_meter, current_span_id
from ai_arch_toolkit.core._pricing import pricing
from ai_arch_toolkit.core._redaction import Redactor, redacted_traceback
from ai_arch_toolkit.core._response import ToolCall, Usage
from ai_arch_toolkit.core._sync import _run_sync
from ai_arch_toolkit.core._tools._approval import ApprovalHandler
from ai_arch_toolkit.core._tools._billing import Billed, billing
from ai_arch_toolkit.core._tools._convert import typed_arguments
from ai_arch_toolkit.core._tools._definition import (
    ToolDefinition,
    ToolRuntimePolicy,
    one_per_name,
)
from ai_arch_toolkit.core._tools._governance import (
    ApprovalGate,
    ExecutionContext,
    GateBlock,
    GateDryRun,
    GateResult,
    RunState,
    ToolGate,
    default_redactor,
)
from ai_arch_toolkit.core._tools._result import ToolFailure, ToolResult, _format_value, line_cut
from ai_arch_toolkit.core._tools._schema import callable_name, tool_schema
from ai_arch_toolkit.core._tools._validation import (
    ArgumentError,
    bind_arguments,
    validate_arguments,
)

logger = logging.getLogger(__name__)

# --- Resolution ---------------------------------------------------------------


def _entry_name(entry: object) -> str | None:
    """The name the model calls an entry of a ``tools`` list by, or ``None`` for one without a
    name of the app's: a server tool, a dict already in wire form, a ``ToolGroup`` (whose tools
    ``prepare_tools`` names one by one), anything else that is not callable.

    A tool's name is its definition's, else its function's (a partial's too); a tool dict's is
    its ``"name"``. ``prepare_tools`` and the executor name entries with it, so that a list one
    of them takes, the other takes too (D62).
    """
    if isinstance(entry, dict):
        name = None if entry.get("_server_tool") else entry.get("name")
        return name if isinstance(name, str) and name else None
    if not callable(entry):
        return None
    definition = getattr(entry, "__tool_definition__", None)
    return definition.schema.name if definition is not None else callable_name(entry)


def _is_group(entry: object) -> bool:
    """Whether an entry is a ``ToolGroup``, which this module comes before and cannot import."""
    return hasattr(type(entry), "runtime_definitions")


def _named(entry: Any) -> list[tuple[str | None, object, tuple[str | None, Any]]]:
    """An entry by its name, or a group once by the name of each tool it holds."""
    if _is_group(entry):
        held = entry.runtime_definitions
        return [(d.schema.name, d.fn, (d.schema.name, entry)) for d in held]
    name = _entry_name(entry)
    return [(name, entry, (name, entry))]


def _resolve_fn(tool_call: ToolCall, tools: Sequence[Any]) -> Any:
    """Find the callable a tool call names, or the ``ToolGroup`` that holds it; a tool dict names
    no callable.

    Raises:
        ValueError: Two different tools in ``tools`` share a name (D62); the same tool met
            again counts once.
        KeyError: No callable has the call's name.
    """
    for name, held in one_per_name(named for entry in tools for named in _named(entry)):
        if name == tool_call.name and (callable(held) or _is_group(held)):
            return held
    msg = f"Unknown tool: {tool_call.name!r}"
    raise KeyError(msg)


def _definition_for(fn: Callable[..., Any]) -> ToolDefinition:
    """Return the canonical ``ToolDefinition`` for a callable.

    Decorated functions carry one; plain callables get a synthesized definition
    with an inferred schema and a default (low-risk, no-approval) policy. A definition whose
    ``fn`` is another function was copied onto ``fn`` (``functools.wraps`` copies the wrapped
    tool's ``__dict__``): it keeps its schema and policy, and runs ``fn``, the wrapper.
    """
    definition = getattr(fn, "__tool_definition__", None)
    if definition is None:
        return ToolDefinition(fn=fn, schema=tool_schema(fn), policy=ToolRuntimePolicy())
    return definition if definition.fn is fn else replace(definition, fn=fn)


# --- Invocation ---------------------------------------------------------------


class _TimedOut(Exception):
    """The executor stopped waiting for a tool."""


def _in_thread(call: Callable[[], Any]) -> concurrent.futures.Future[Any]:
    """Run ``call`` in a daemon thread of its own, inside a copy of the caller's context.

    A thread cannot be killed, so a tool the executor stopped waiting for may still be running.
    Unlike the default executor's threads, a daemon thread never holds up ``asyncio.run`` or the
    end of the process.
    """
    future: concurrent.futures.Future[Any] = concurrent.futures.Future()
    context = contextvars.copy_context()

    def run() -> None:
        if not future.set_running_or_notify_cancel():
            return
        try:
            future.set_result(context.run(call))
        except BaseException as exc:  # handed to whoever waits on the future
            future.set_exception(exc)

    threading.Thread(target=run, name="tool", daemon=True).start()
    return future


async def _call(fn: Callable[..., Any], positional: list[Any], keywords: dict[str, Any]) -> Any:
    """Call a tool from async code: coroutine functions on the loop, the rest in a thread.

    A sync function that returns an awaitable has it awaited here.
    """
    if inspect.iscoroutinefunction(fn):
        return await fn(*positional, **keywords)
    thread = _in_thread(functools.partial(fn, *positional, **keywords))
    value = await asyncio.wrap_future(thread)
    if inspect.isawaitable(value):
        return await value
    return value


async def _invoke(
    fn: Callable[..., Any],
    positional: list[Any],
    keywords: dict[str, Any],
    timeout_s: float | None,
) -> Any:
    """Await the tool for at most ``timeout_s``; a coroutine tool is cancelled at the deadline.

    Raises:
        _TimedOut: The deadline passed. A ``TimeoutError`` the tool raised itself propagates.
    """
    deadline = asyncio.timeout(timeout_s)
    try:
        async with deadline:
            return await _call(fn, positional, keywords)
    except TimeoutError:
        if deadline.expired():
            raise _TimedOut from None
        raise


# --- Limits -------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Limits:
    """Bounds on one call. As a group's ceiling, each bound only ever tightens the tool's."""

    max_output_chars: int | None = None
    timeout_s: float | None = None

    def over(self, policy: ToolRuntimePolicy) -> _Limits:
        """The stricter of this ceiling and the tool's policy, bound by bound."""
        return _Limits(
            _stricter(self.max_output_chars, policy.max_output_chars),
            _stricter(self.timeout_s, policy.timeout_s),
        )


_NO_CEILING = _Limits()


def _stricter[N: (int, float)](ceiling: N | None, own: N | None) -> N | None:
    if ceiling is None:
        return own
    if own is None:
        return ceiling
    return min(ceiling, own)


# The footer vocabulary of the toolkit's windows; the executor knows no call that reads on.
_TRUNCATION_NOTE = "\n[chars 0-{kept} of {chars} | cut at the output limit; ask for less]"


def _cut_note(kept: int, chars: int) -> str:
    return _TRUNCATION_NOTE.format(kept=kept, chars=chars)


def _cut_metadata(result: ToolResult, kept: int, chars: int) -> dict[str, Any]:
    return {**result.metadata, "truncated": {"chars": chars, "kept": kept}}


def _bounded(result: ToolResult, max_output_chars: int | None) -> ToolResult:
    """``result`` with the text the model reads cut to ``max_output_chars``, and the cut noted.

    The cut falls on a line break when one lies in the kept text's second half. A value
    (structured or not) becomes its cut model text; an error keeps its type and has its message
    cut the same way.
    """
    text = result.to_model_text()
    if max_output_chars is None or len(text) <= max_output_chars:
        return result
    if result.error is None:
        kept = line_cut(text, 0, max_output_chars)
        value = text[:kept] + _cut_note(kept, len(text))
        return replace(result, value=value, metadata=_cut_metadata(result, kept, len(text)))
    if not result.error.safe_to_show:
        return result  # the model reads a fixed sentence
    message = result.error.message
    prefix = len(text) - len(message)
    cut = line_cut(message, 0, max(max_output_chars - prefix, 0))
    error = replace(result.error, message=message[:cut] + _cut_note(prefix + cut, len(text)))
    return replace(result, error=error, metadata=_cut_metadata(result, prefix + cut, len(text)))


def _timed_out(tool_call: ToolCall, timeout_s: float | None) -> ToolResult:
    return ToolResult.failure(
        "timeout",
        f"Tool {tool_call.name!r} did not finish within {timeout_s:g}s",
        retryable=True,
        details={"tool_name": tool_call.name, "timeout_s": timeout_s},
    )


def _validated(definition: ToolDefinition, tool_call: ToolCall, arguments: Any) -> ToolCall:
    """The call with its arguments validated and coerced against the tool's schema.

    They stay JSON, for the gates and the audit, but must also make what the tool's annotations
    say and bind to its signature, so a gate never asks a person about a call that cannot run.

    Raises:
        ArgumentError: The arguments don't fit the schema, the annotations or the signature.
    """
    coerced = validate_arguments(definition.fn, definition.schema.input_schema, arguments)
    bind_arguments(definition.fn, typed_arguments(definition.fn, coerced))
    return replace(tool_call, input=coerced)


def _validation_failure(
    tool_call: ToolCall, error: ArgumentError, audit: dict[str, Any], redactor: Redactor
) -> ToolResult:
    details: dict[str, Any] = {"tool_name": tool_call.name}
    if error.argument is not None:
        details["argument"] = error.argument
    result = ToolResult.failure(
        "validation_error",
        f"Tool {tool_call.name!r} {redactor.redact_text(str(error))}",
        details=details,
    )
    return _with_audit(result, audit, redactor)


# --- Result helpers -----------------------------------------------------------


def _format_result(result: Any) -> str:
    """Convert a tool result to string for LLM consumption."""
    if isinstance(result, ToolResult):
        return result.to_model_text()
    return _format_value(result)


def _coerce_result(value: Any) -> ToolResult:
    """Normalize a tool return value into a ToolResult."""
    if isinstance(value, ToolResult):
        return value
    return ToolResult.success(value)


def _result_from_exception(tool_name: str, exc: Exception, redactor: Redactor) -> ToolResult:
    """Convert an exception raised by a tool to a structured, redacted result.

    A :class:`ToolFailure` keeps the type and ``retryable`` its tool gave; any other exception is
    a ``runtime_error``. Arguments were validated and bound before the call, so any exception here
    — ``TypeError`` included — comes from the tool itself. Exception text is *redacted* (not
    hidden): the agent still sees useful messages like "backend down", but secret-shaped
    substrings are stripped.
    """
    message = redactor.redact_text(error_text(exc))  # a TimeoutError says nothing by itself
    if isinstance(exc, ToolFailure):  # the tool said what happened (D37, D42)
        details = {**redactor.redact(exc.error.details), "tool_name": tool_name}
        return ToolResult(ok=False, error=replace(exc.error, message=message, details=details))
    return ToolResult.failure(
        "runtime_error",
        message,
        retryable=True,
        details={"tool_name": tool_name, "exception_type": type(exc).__name__},
    )


def _gate_raised(
    exc: Exception, gate: ToolGate, call: ToolCall, audit: dict[str, Any], redactor: Redactor
) -> ToolResult:
    """The result of a call whose gate, or the approval handler it asks, raised or answered what
    is no decision: the tool does not run, and the crash is logged, for the app has a mistake.

    A budget denial (a handler may ask an LLM) is terminal, as in :func:`_failed`: it propagates.
    """
    if isinstance(exc, AdmissionDenied):
        raise exc
    crash = redacted_traceback(exc, redactor)
    logger.warning("tool %r did not run: %s raised\n%s", call.name, type(gate).__name__, crash)
    return _with_audit(_result_from_exception(call.name, exc, redactor), audit, redactor)


def _with_audit(result: ToolResult, audit: dict[str, Any], redactor: Redactor) -> ToolResult:
    """Attach redaction-safe audit metadata under ``metadata['audit']``."""
    if not audit:
        return result
    redacted = redactor.redact(audit)
    existing = result.metadata.get("audit", {})
    return replace(result, metadata={**result.metadata, "audit": {**existing, **redacted}})


def _block_result(
    block: GateBlock, tool_call: ToolCall, audit: dict[str, Any], redactor: Redactor
) -> ToolResult:
    result = ToolResult.failure(
        block.error_type,
        block.message,
        retryable=block.retryable,
        safe_to_show=block.safe_to_show,
        details={"tool_name": tool_call.name},
    )
    return _with_audit(result, {**audit, **block.audit}, redactor)


def _dry_run_result(tool_call: ToolCall, audit: dict[str, Any], redactor: Redactor) -> ToolResult:
    result = ToolResult.success(
        f"[dry-run] would call {tool_call.name}",
        metadata={"governance": {"outcome": "dry_run", "executed": False}},
    )
    return _with_audit(result, audit, redactor)


def _max_calls_block(
    tool_call: ToolCall, limit: int, audit: dict[str, Any], redactor: Redactor
) -> ToolResult:
    return _block_result(
        GateBlock(
            error_type="max_calls_exceeded",
            message=f"Tool blocked by governance: max tool calls exceeded ({limit}).",
        ),
        tool_call,
        audit,
        redactor,
    )


# --- Pipeline -----------------------------------------------------------------

_NO_USAGE = Usage()  # tools consume no tokens
_ZERO_COST = Cost.known(Money.zero())


def _meter_tool_open(tool_call: ToolCall) -> tuple[MeterOperation | None, Cost | None]:
    """Open + start a metered op for a tool that is about to run, or ``(None, …)`` if unmetered.

    Called only after gates + max-calls pass, so a blocked/dry-run tool is never metered.
    ``AdmissionDenied`` from ``open`` propagates (terminal — a tool executor never converts it
    to a ``ToolResult``; only the flow executor does). The cost is a custom pricer's for the whole
    call, or ``None``: the call is then charged the units its service billed, at the table's price
    (D56), which the admission held one of.
    """
    scope = current_meter()
    if scope is None:
        return None, _ZERO_COST
    request = OperationRequest(
        kind="tool",
        parent_span_id=current_span_id() or scope.run_span_id,
        metadata={"tool": tool_call.name},
    )
    op = scope.open(request)
    op.mark_started()
    if scope.pricer is None:
        return op, None
    # A custom pricer prices the whole call. One that RAISES or returns an estimate (settle
    # rejects estimates) must not flip a successful tool into an error OR leak this started op:
    # it may know models only, so the tool is charged as with no custom pricer.
    try:
        cost = scope.pricer.price(request, _NO_USAGE)
    except Exception:
        logger.exception("pricer %r raised pricing a tool; using the table", scope.pricer)
        return op, None
    return op, None if cost.kind == "estimated" else cost


@dataclass(frozen=True, slots=True)
class _Admitted:
    """A call that passed validation and every gate, with its arguments bound."""

    tool_call: ToolCall
    audit: dict[str, Any]
    positional: list[Any]
    keywords: dict[str, Any]


def _apply(
    decision: GateResult | None,
    definition: ToolDefinition,
    current: ToolCall,
    audit: dict[str, Any],
    redactor: Redactor,
) -> tuple[ToolCall, dict[str, Any]] | ToolResult:
    """One gate's decision: the call as the gate left it, or the result that stops it."""
    if decision is None:
        return current, audit
    if isinstance(decision, GateBlock):
        return _block_result(decision, current, audit, redactor)
    if isinstance(decision, GateDryRun):
        return _dry_run_result(current, {**audit, **decision.audit}, redactor)
    audit = {**audit, **decision.audit}
    try:
        return _validated(definition, current, decision.args), audit
    except ArgumentError as error:
        return _validation_failure(current, error, audit, redactor)


def _bind(
    definition: ToolDefinition, current: ToolCall, audit: dict[str, Any], redactor: Redactor
) -> _Admitted | ToolResult:
    try:
        typed = typed_arguments(definition.fn, current.input)
        positional, keywords = bind_arguments(definition.fn, typed)
    except ArgumentError as error:
        return _validation_failure(current, error, audit, redactor)
    return _Admitted(current, audit, positional, keywords)


def _admit_sync(
    definition: ToolDefinition,
    tool_call: ToolCall,
    gates: Sequence[ToolGate],
    redactor: Redactor,
) -> _Admitted | ToolResult:
    """Validate, then pass every gate (each sees the arguments as the previous one left them)."""
    try:
        current = _validated(definition, tool_call, tool_call.input)
    except ArgumentError as error:
        return _validation_failure(tool_call, error, {}, redactor)
    audit: dict[str, Any] = {}
    for gate in gates:
        try:
            decision = gate.check_sync(ExecutionContext(definition=definition, tool_call=current))
            step = _apply(decision, definition, current, audit, redactor)
        except Exception as exc:
            return _gate_raised(exc, gate, current, audit, redactor)
        if isinstance(step, ToolResult):
            return step
        current, audit = step
    return _bind(definition, current, audit, redactor)


async def _admit(
    definition: ToolDefinition,
    tool_call: ToolCall,
    gates: Sequence[ToolGate],
    redactor: Redactor,
) -> _Admitted | ToolResult:
    """Validate, then pass every gate (each sees the arguments as the previous one left them)."""
    try:
        current = _validated(definition, tool_call, tool_call.input)
    except ArgumentError as error:
        return _validation_failure(tool_call, error, {}, redactor)
    audit: dict[str, Any] = {}
    for gate in gates:
        try:
            decision = await gate.check(ExecutionContext(definition=definition, tool_call=current))
            step = _apply(decision, definition, current, audit, redactor)
        except Exception as exc:
            return _gate_raised(exc, gate, current, audit, redactor)
        if isinstance(step, ToolResult):
            return step
        current, audit = step
    return _bind(definition, current, audit, redactor)


def _billed_cost(billed: Billed) -> Cost:
    """What the call's services billed, at the table's price per unit (D56)."""
    total = Money.zero()
    for name, units in billed:
        price = pricing.get_tool(name)
        if price is None:
            return Cost.unknown(f"no price for the paid tool {name!r}")
        total = total + Money.from_usd(price.per_unit) * units
    return Cost.known(total)


def _failure_cost(
    name: str, priced: Cost | None, exc: BaseException, billed: Billed
) -> Cost | None:
    """What a tool that did not end cost: the units billed so far. One stopped before its service
    answered may still be billed the unit its call held, which nobody will report: that much is
    uncertain."""
    if billed:
        return _billed_cost(billed)
    if not isinstance(exc, _TimedOut | asyncio.CancelledError):
        return None
    if priced is None:
        price = pricing.get_tool(name)
        priced = Cost.known(Money.from_usd(price.per_unit)) if price is not None else _ZERO_COST
    if priced == _ZERO_COST:
        return None
    return Cost.unknown(
        "the tool was stopped before its service answered",
        at_most=priced.amount if priced.kind == "known" else priced.at_most,
    )


def _finished(
    op: MeterOperation | None,
    cost: Cost | None,
    admitted: _Admitted,
    value: Any,
    redactor: Redactor,
    billed: Billed,
) -> ToolResult:
    result = _with_audit(_coerce_result(value), admitted.audit, redactor)
    if op is not None:
        op.settle(usage=_NO_USAGE, cost=cost if cost is not None else _billed_cost(billed))
    return result


def _failed(
    op: MeterOperation | None,
    cost: Cost | None,
    exc: BaseException,
    admitted: _Admitted,
    limits: _Limits,
    redactor: Redactor,
    billed: Billed,
) -> ToolResult:
    """The result of a tool that raised or ran out of time; the op keeps its count, and costs
    only what a paid service billed before the failure.

    A budget denial is terminal and a cancellation is not the tool's: both propagate.
    """
    if op is not None:
        op.fail("unbilled", cost=_failure_cost(admitted.tool_call.name, cost, exc, billed))
    if isinstance(exc, _TimedOut):
        result = _timed_out(admitted.tool_call, limits.timeout_s)
    elif isinstance(exc, AdmissionDenied) or not isinstance(exc, Exception):
        raise exc
    else:
        result = _result_from_exception(admitted.tool_call.name, exc, redactor)
    return _with_audit(result, admitted.audit, redactor)


def _run_tool_sync(
    definition: ToolDefinition,
    tool_call: ToolCall,
    *,
    gates: Sequence[ToolGate],
    run_state: RunState,
    max_calls: int | None,
    redactor: Redactor,
    ceiling: _Limits = _NO_CEILING,
) -> ToolResult:
    limits = ceiling.over(definition.policy)
    admitted = _admit_sync(definition, tool_call, gates, redactor)
    if isinstance(admitted, ToolResult):
        return _bounded(admitted, limits.max_output_chars)
    if max_calls is not None and not run_state.take(max_calls):
        return _max_calls_block(admitted.tool_call, max_calls, admitted.audit, redactor)
    op, cost = _meter_tool_open(admitted.tool_call)  # AdmissionDenied here is terminal
    fn, args = definition.fn, (admitted.positional, admitted.keywords)
    with billing() as billed:
        try:
            # A loop of the sync path's own: a timed-out tool's daemon thread does not hold it.
            value = _run_sync(_invoke(fn, *args, limits.timeout_s))
            result = _finished(op, cost, admitted, value, redactor, billed)
        except BaseException as exc:
            result = _failed(op, cost, exc, admitted, limits, redactor, billed)
    return _bounded(result, limits.max_output_chars)


async def _arun_tool(
    definition: ToolDefinition,
    tool_call: ToolCall,
    *,
    gates: Sequence[ToolGate],
    run_state: RunState,
    max_calls: int | None,
    redactor: Redactor,
    ceiling: _Limits = _NO_CEILING,
) -> ToolResult:
    limits = ceiling.over(definition.policy)
    admitted = await _admit(definition, tool_call, gates, redactor)
    if isinstance(admitted, ToolResult):
        return _bounded(admitted, limits.max_output_chars)
    if max_calls is not None and not run_state.take(max_calls):
        return _max_calls_block(admitted.tool_call, max_calls, admitted.audit, redactor)
    op, cost = _meter_tool_open(admitted.tool_call)  # AdmissionDenied here is terminal
    fn, args = definition.fn, (admitted.positional, admitted.keywords)
    with billing() as billed:
        try:
            value = await _invoke(fn, *args, limits.timeout_s)
            result = _finished(op, cost, admitted, value, redactor, billed)
        except BaseException as exc:
            result = _failed(op, cost, exc, admitted, limits, redactor, billed)
    return _bounded(result, limits.max_output_chars)


# --- Public free functions ----------------------------------------------------


def execute_tool(
    tool_call: ToolCall,
    tools: Sequence[Any],
    *,
    approval_handler: ApprovalHandler | None = None,
) -> ToolResult:
    """Execute a tool call synchronously, returning a structured ``ToolResult``.

    ``tools`` is a list as ``llm.complete(tools=...)`` takes it. A call to a tool of a
    ``ToolGroup`` in it runs through the group: its gates, its handler and its ``max_calls``,
    not ``approval_handler``.

    Raises:
        ValueError: Two different tools in ``tools`` share a name; nothing runs.
    """
    try:
        found = _resolve_fn(tool_call, tools)
    except KeyError:
        return ToolResult.failure(
            "unknown_tool",
            f"Unknown tool: {tool_call.name!r}",
            details={"tool_name": tool_call.name},
        )
    if _is_group(found):
        return found.execute(tool_call)
    return _run_tool_sync(
        _definition_for(found),
        tool_call,
        gates=(ApprovalGate(approval_handler),),
        run_state=RunState(),
        max_calls=None,
        redactor=default_redactor(),
    )


async def async_execute_tool(
    tool_call: ToolCall,
    tools: Sequence[Any],
    *,
    approval_handler: ApprovalHandler | None = None,
) -> ToolResult:
    """Execute a tool call asynchronously, returning a structured ``ToolResult``.

    ``tools`` is a list as ``llm.complete(tools=...)`` takes it. A call to a tool of a
    ``ToolGroup`` in it runs through the group: its gates, its handler and its ``max_calls``,
    not ``approval_handler``.

    Raises:
        ValueError: Two different tools in ``tools`` share a name; nothing runs.
    """
    try:
        found = _resolve_fn(tool_call, tools)
    except KeyError:
        return ToolResult.failure(
            "unknown_tool",
            f"Unknown tool: {tool_call.name!r}",
            details={"tool_name": tool_call.name},
        )
    if _is_group(found):
        return await found.async_execute(tool_call)
    return await _arun_tool(
        _definition_for(found),
        tool_call,
        gates=(ApprovalGate(approval_handler),),
        run_state=RunState(),
        max_calls=None,
        redactor=default_redactor(),
    )
