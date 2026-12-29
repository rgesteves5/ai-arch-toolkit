"""What a tool loop tells the model of its turns, in a user message no person wrote."""

from __future__ import annotations

import re

_COUNTER = r"\[Turn \d+/\d+(?: — FINAL)?\]"
_LAST = "This is your last turn. Provide your final answer as text. Do not call any tools."
_NOTE = re.compile(rf"{_COUNTER}|(?:{_COUNTER} )?{re.escape(_LAST)}")


def turn_counter(turn: int, turns: int) -> str:
    """The note that says which turn it is."""
    return f"[Turn {turn}/{turns}]"


def last_turn_note(turn: int, turns: int, *, counted: bool) -> str:
    """The note that asks for the answer, with the count when the loop shows it."""
    return f"[Turn {turn}/{turns} — FINAL] {_LAST}" if counted else _LAST


def is_turn_note(content: object) -> bool:
    """Whether a user message is the loop's own, not a question."""
    return isinstance(content, str) and _NOTE.fullmatch(content) is not None


def is_last_turn_note(content: object) -> bool:
    """Whether a user message is the loop's request for its answer: tools asked for after it do
    not run."""
    return is_turn_note(content) and str(content).endswith(_LAST)
