"""Shared helpers for flow factories."""

from __future__ import annotations

import inspect
import re
from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import Any, TypedDict, cast

from ai_arch_toolkit.core._content import CachePart, Content
from ai_arch_toolkit.core._llm import LLM
from ai_arch_toolkit.core._policy import Policy
from ai_arch_toolkit.core._tools._group import ToolGroup
from ai_arch_toolkit.core._trace import TraceCapture
from ai_arch_toolkit.toolkit._shape import Free
from ai_arch_toolkit.toolkit.budget import BudgetPolicy

__all__ = [
    "LLM_KWARGS",
    "RESERVED_LLM_KWARGS",
    "TOOLS_PLACEHOLDER",
    "FlowOptions",
    "check_evaluator",
    "check_llm_kwargs",
    "first_word",
    "nested",
    "numbered_items",
    "parse_score",
    "parse_steps",
    "score_with",
    "substitute_tools",
    "task_text",
    "with_system",
]

TOOLS_PLACEHOLDER = "{tools}"

# The conversation, ``llm.complete``'s one positional parameter, named as its signature names it.
_CONVERSATION = next(name for name in inspect.signature(LLM.complete).parameters if name != "self")

# The arguments every strategy gives ``llm.complete`` itself, each with where its value comes from.
# In ``llm_kwargs`` one would clash with the strategy's own, or, for ``tools`` in a call that sends
# none (``completion``, a planner, a solver), reach the provider past the tools the agent declares.
# The rule holds for every strategy, a registered one too: the spec has its own ``system``, and the
# agent its own tools.
RESERVED_LLM_KWARGS: Mapping[str, str] = MappingProxyType(
    {
        _CONVERSATION: "the strategy builds the messages from the task",
        "system": "the strategy sends its own system prompt; set system, or the phase's own",
        "tools": "the strategy sends the tools it was given, and only to the calls that run them",
    }
)

LLM_KWARGS = Free(reserved=RESERVED_LLM_KWARGS)
"""The shape of a strategy's extra ``llm.complete`` arguments: any, but ``RESERVED_LLM_KWARGS``."""

# A number, with its sign when it has one: the hyphen of "0.4-0.6" and of "GPT-5" is not a sign.
_NUMBER_RE = re.compile(r"(?<![\w.])-\d*\.?\d+|\d*\.?\d+")
# What a reply says of the scale, not of the answer: "0.0-1.0", "from 0 to 1", "/1.0", "out of 1",
# "(1 = best)".
_ZERO, _ONE = r"0(?:\.0+)?", r"1(?:\.0+)?"
_SCALE_RE = re.compile(
    rf"(?<![\d.]){_ZERO}\s*(?:[-\u2013\u2014]|to|and)\s*{_ONE}(?![\d.]*\d)"
    rf"|(?:/|\bout of)\s*{_ONE}(?![\d.]*\d)"
    rf"|\([^()]*(?<![\d.])(?:{_ZERO}|{_ONE})\s*(?:=|is\b|means\b)[^()]*\)",
    re.IGNORECASE,
)

_FIRST_WORD_RE = re.compile(r"\W*(\w+)")

# The list most plans are: "1. text" at the margin.
_ITEM_RE = re.compile(r"^\d+\.\s+(.+)", re.MULTILINE)
# A list item and its number, in the other shapes models write them: "1)", "**1.**", "Step 1:",
# "### Step 1.", "- 1.". The indentation tells a step from the details below it.
_STEP_RE = re.compile(
    r"^(?P<indent>[^\S\n]*)(?:#+\s+|[-*+]\s+)?(?P<bold>\*\*|__)?"
    r"(?:step\s+\d+(?:[.):]|\s+-)|\d{1,3}[.):])"
    r"(?P<closed>\*\*|__)?[^\S\n]+(?P<text>\S.*)$",
    re.MULTILINE | re.IGNORECASE,
)


class FlowOptions(TypedDict, total=False):
    """The options a flow factory hands, unchanged, to the ``Flow`` it builds.

    Each factory takes them as keyword arguments; one left out keeps the ``Flow`` default.

    Attributes:
        timeout: Wall-clock limit, in seconds, for a whole run (``None``, the default: none).
        trace_capture: What each step's trace records: key names (``"keys"``, the default), deep
            copies (``"full"``), or neither (``"none"``).
        policy: Default policy for each step of the flow.
        budget_policy: Cumulative budget for a run of the flow. ``run(budget_policy=...)``
            overrides it, and a flow run inside another runs under the outer one's.
    """

    timeout: float | None
    trace_capture: TraceCapture
    policy: Policy | None
    budget_policy: BudgetPolicy | None


def check_llm_kwargs(
    kwargs: Mapping[str, Any] | None, where: str = "llm_kwargs"
) -> dict[str, Any]:
    """Return a copy of ``kwargs`` (empty for ``None``) once it has the ``LLM_KWARGS`` shape.

    Raises:
        ShapeError: ``kwargs`` is not a mapping, or holds a reserved key; the message names it
            and says why. It is a ``ValueError``.
    """
    given = {} if kwargs is None else kwargs
    LLM_KWARGS.check(given, where)
    return dict(given)


def nested(options: FlowOptions) -> FlowOptions:
    """What a flow run inside a step of this one takes from its options: the trace capture.

    The inner run's steps are recorded as that step's children, so they record what this flow's
    steps record. The rest stays with this flow: its deadline and budget already cover the inner
    run (the two share the meter scope), and its policy governs its own steps.
    """
    return {"trace_capture": options["trace_capture"]} if "trace_capture" in options else {}


def parse_score(text: str) -> float:
    """Read an evaluator's score from its reply: the last number in [0, 1], or 0.5 without one.

    The last one, because a reply may first name a step, as in ``Step 2 looks strong: 0.9``. The
    ends of the scale are not a score: ``Score (0.0-1.0): 0.8``, ``0.7/1.0`` and ``0.3 (1 = best)``
    read as 0.8, 0.7 and 0.3. A number just below the range (``-0.5``) is its lowest score.
    """
    said = _SCALE_RE.sub(" ", text)
    scores = [score for score in map(float, _NUMBER_RE.findall(said)) if -1.0 <= score <= 1.0]
    return max(scores[-1], 0.0) if scores else 0.5


def parse_steps(text: str) -> list[str]:
    """The steps of a plan: its numbered items, or the whole text as one step when it has none.

    Empty only for an empty text: a plan in another form is never dropped in silence.
    """
    return numbered_items(text) or [whole for whole in (text.strip(),) if whole]


def numbered_items(text: str) -> list[str]:
    """The items of a numbered list, as models write one (``1.``, ``1)``, ``**1.**``,
    ``Step 1:``, indented or not).

    With ``1.`` items at the margin, those are the list, and what looks like another shape is
    around it: a heading (``### Step 1: Gather``), a note. Else an item indented deeper than the
    rest is a detail of the one above, not an item of its own.
    """
    if plain := _ITEM_RE.findall(text):
        return [item.strip() for item in plain]
    items = list(_STEP_RE.finditer(text))
    margin = min((len(item["indent"].expandtabs()) for item in items), default=0)
    return [_step_text(item) for item in items if len(item["indent"].expandtabs()) == margin]


def _step_text(item: re.Match[str]) -> str:
    """An item's text, without the bold that opened before its number."""
    text = item["text"].strip()
    if item["bold"] and not item["closed"]:
        text = text.replace(item["bold"], "", 1)
    return text


def task_text(task: Content) -> str:
    """The task as the text a strategy puts in its prompts.

    Raises:
        ValueError: The task has a part that is not text (an image, a document). These strategies
            quote the task inside other prompts, where such a part would go as its Python form.
    """
    if isinstance(task, str):
        return task
    texts: list[str] = []
    for part in task:
        if isinstance(part, CachePart):
            texts.append(part.content)
        elif isinstance(part, str):
            texts.append(part)
        else:
            raise ValueError(
                f"this strategy takes a task of text, not {type(part).__name__}: use 'react' or "
                "'completion', which send the parts as they are, or describe it in text first"
            )
    return "\n".join(texts)


def first_word(reply: str) -> str:
    """A reply's first word, in capitals: the verdict a prompt asks it to start with."""
    word = _FIRST_WORD_RE.match(reply)
    return word.group(1).upper() if word is not None else ""


def with_system(system: str, phase: str) -> str:
    """A phase's prompt after the agent's own, when it has one."""
    return f"{system}\n\n{phase}" if system else phase


def check_evaluator(evaluator: Callable[[str, str], float], where: str) -> None:
    """Refuse an ``async`` evaluator when the flow is built, before any call is paid for.

    Raises:
        ValueError: ``evaluator`` is a coroutine function, or an object with an async ``__call__``.
    """
    called = type(evaluator).__call__
    if inspect.iscoroutinefunction(evaluator) or inspect.iscoroutinefunction(called):
        raise ValueError(
            f"{where} must be a plain function (task, answer) -> score, not an async one"
        )


def score_with(
    evaluator: Callable[[str, str], float], where: str, task: str, answer: str
) -> float:
    """The evaluator's score.

    Raises:
        TypeError: It returned something that is not a number.
    """
    score: Any = evaluator(task, answer)
    if inspect.iscoroutine(score):
        score.close()  # it will not be awaited: no warning beside the error below
    try:
        return float(cast(float, score))
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{where} must return a number, got {type(score).__name__}") from exc


def substitute_tools(prompt: str, tools: ToolGroup) -> str:
    """Replace a literal ``{tools}`` token with the rendered tool catalog.

    This is the only substitution flow factories perform on prompts. A prompt
    without the token passes through byte-identical — the framework never
    appends tool text a caller did not declare. An empty group renders
    ``(none)``. Exact-token replacement (not ``str.format``) keeps other braces
    in prompts, such as JSON examples or ``#E{n}`` syntax, untouched.
    """
    if TOOLS_PLACEHOLDER not in prompt:
        return prompt
    rendered = "\n".join(
        f"- {d['name']}: {d.get('description', 'No description')}" for d in tools.definitions
    )
    return prompt.replace(TOOLS_PLACEHOLDER, rendered or "(none)")
