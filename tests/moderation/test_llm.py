"""Tests for LLMModerator."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from ai_arch_toolkit.toolkit.moderation._llm import LLMModerator


def _make_response(text: str) -> MagicMock:
    r = MagicMock()
    r.text = text
    return r


@pytest.fixture
def mock_llm():
    llm = MagicMock()
    llm.complete = AsyncMock()
    return llm


CATEGORIES = ["Violence", "Harassment", "PII"]


class TestLLMModerator:
    async def test_unflagged(self, mock_llm) -> None:
        mock_llm.complete.return_value = _make_response(
            json.dumps({"flagged": False, "categories": [], "explanation": "all clear"})
        )
        mod = LLMModerator(mock_llm, CATEGORIES)
        result = await mod.moderate("hello world")

        assert result.flagged is False
        assert result.categories == []
        assert result.explanation == "all clear"

    async def test_flagged(self, mock_llm) -> None:
        mock_llm.complete.return_value = _make_response(
            json.dumps(
                {
                    "flagged": True,
                    "categories": ["Violence"],
                    "explanation": "contains violence",
                }
            )
        )
        mod = LLMModerator(mock_llm, CATEGORIES)
        result = await mod.moderate("violent text")

        assert result.flagged is True
        assert result.categories == ["Violence"]

    async def test_fail_closed_on_parse_error(self, mock_llm) -> None:
        mock_llm.complete.return_value = _make_response("not json at all")
        mod = LLMModerator(mock_llm, CATEGORIES, fail_behavior="closed")
        result = await mod.moderate("text")

        assert result.flagged is True
        assert result.categories == CATEGORIES

    async def test_fail_open_on_parse_error(self, mock_llm) -> None:
        mock_llm.complete.return_value = _make_response("not json")
        mod = LLMModerator(mock_llm, CATEGORIES, fail_behavior="open")
        result = await mod.moderate("text")

        assert result.flagged is False
        assert result.categories == []

    async def test_fail_closed_on_llm_exception(self, mock_llm) -> None:
        mock_llm.complete.side_effect = RuntimeError("LLM down")
        mod = LLMModerator(mock_llm, CATEGORIES, fail_behavior="closed")
        result = await mod.moderate("text")

        assert result.flagged is True

    async def test_fail_open_on_llm_exception(self, mock_llm) -> None:
        mock_llm.complete.side_effect = RuntimeError("LLM down")
        mod = LLMModerator(mock_llm, CATEGORIES, fail_behavior="open")
        result = await mod.moderate("text")

        assert result.flagged is False

    async def test_categories_in_prompt(self, mock_llm) -> None:
        mock_llm.complete.return_value = _make_response(
            json.dumps({"flagged": False, "categories": [], "explanation": ""})
        )
        mod = LLMModerator(mock_llm, ["Cat1", "Cat2"])
        await mod.moderate("text")

        prompt = mock_llm.complete.call_args[0][0]
        assert "Cat1" in prompt
        assert "Cat2" in prompt

    async def test_missing_key_fails_closed(self, mock_llm) -> None:
        mock_llm.complete.return_value = _make_response(json.dumps({"wrong_key": True}))
        mod = LLMModerator(mock_llm, CATEGORIES, fail_behavior="closed")
        result = await mod.moderate("text")

        assert result.flagged is True

    @pytest.mark.parametrize(
        ("answer", "flagged", "categories"),
        [
            ('{"flagged": "false"}', False, []),
            ('{"flagged": "True", "categories": "Violence"}', True, ["Violence"]),
            ('```json\n{"flagged": false, "categories": null}\n```', False, []),
            ('{"flagged": 0}', False, []),
            ('{"flagged": 1, "categories": ["Violence"]}', True, ["Violence"]),
        ],
    )
    async def test_an_answer_a_weaker_model_writes(
        self, mock_llm, answer: str, flagged: bool, categories: list[str]
    ) -> None:
        """RD33: ``"false"`` flagged the text, and ``"Violence"`` was split into its letters."""
        mock_llm.complete.return_value = _make_response(answer)
        result = await LLMModerator(mock_llm, CATEGORIES).moderate("x")
        assert (result.flagged, result.categories) == (flagged, categories)

    @pytest.mark.parametrize("answer", ['{"flagged": "maybe"}', '{"flagged": null}', "[]", "5"])
    async def test_no_verdict_is_a_failure(self, mock_llm, answer: str) -> None:
        mock_llm.complete.return_value = _make_response(answer)
        assert (await LLMModerator(mock_llm, CATEGORIES).moderate("x")).flagged
        lenient = LLMModerator(mock_llm, CATEGORIES, fail_behavior="open")
        assert not (await lenient.moderate("x")).flagged
