"""``scripts/test_repl_models.py`` with prepared answers: the tool runs, a wrong answer fails."""

from __future__ import annotations

import pytest
from scripts import test_repl_models as script

from tests.agents.conftest import make_response, make_tool_call
from tests.fake_provider import fake_llm

_RIGHT = ("['apple', 'banana', 'cherry']", "ball", "388")


def _answer_with(monkeypatch: pytest.MonkeyPatch, answers: tuple[str, ...]) -> None:
    turns = []
    for text in answers:
        call = make_tool_call("python_repl", {"code": "17 * 23 + 42 - 45"})
        turns += [make_response("Let me see", tool_calls=(call,)), make_response(text)]
    llm, _ = fake_llm(*turns)
    monkeypatch.setattr(script, "LLM", lambda model, **options: llm)


async def test_the_tool_runs_and_its_call_and_result_are_shown(monkeypatch, capsys) -> None:
    _answer_with(monkeypatch, _RIGHT)
    assert await script.main() == 0
    shown = capsys.readouterr().out
    assert shown.count("TOOL CALL: python_repl(") == 3
    assert shown.count("TOOL RESULT: 388") == 3


async def test_a_wrong_answer_fails_the_run(monkeypatch) -> None:
    _answer_with(monkeypatch, (*_RIGHT[:2], "387"))
    assert await script.main() == 1


async def test_a_model_that_cannot_be_called_fails_the_run(monkeypatch) -> None:
    def no_key(model: str, **options: object) -> None:
        raise ValueError("No API key provided")

    monkeypatch.setattr(script, "LLM", no_key)
    assert await script.main() == 1
