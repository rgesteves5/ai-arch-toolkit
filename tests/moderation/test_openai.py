"""Tests for OpenAIModerator."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import httpx2
import openai
import pytest

from ai_arch_toolkit.core._exceptions import (
    APIError,
    ProviderTimeout,
    RateLimitError,
    ResponseError,
    TransportError,
)

REQUEST = httpx2.Request("POST", "https://api.openai.com/v1/moderations")


def _status(kind: type[openai.APIStatusError], code: int) -> openai.APIStatusError:
    return kind("no", response=httpx2.Response(code, request=REQUEST), body=None)


@pytest.fixture
def mock_openai():
    """Patch the openai module used by the moderator."""
    with patch("ai_arch_toolkit.toolkit.moderation._openai.openai") as mock:
        mock.AsyncOpenAI = MagicMock()
        yield mock


def _make_moderation_result(flagged: bool, categories: dict, scores: dict):
    """Build a mock moderation API response."""
    result = MagicMock()
    result.flagged = flagged
    result.categories.model_dump.return_value = categories
    result.category_scores.model_dump.return_value = scores

    response = MagicMock()
    response.results = [result]
    return response


class TestOpenAIModerator:
    async def test_unflagged(self, mock_openai) -> None:
        from ai_arch_toolkit.toolkit.moderation._openai import OpenAIModerator

        client = mock_openai.AsyncOpenAI.return_value
        client.moderations.create = AsyncMock(
            return_value=_make_moderation_result(
                flagged=False,
                categories={"violence": False, "hate": False},
                scores={"violence": 0.01, "hate": 0.0},
            )
        )

        mod = OpenAIModerator(api_key="test-key")
        result = await mod.moderate("hello world")

        assert result.flagged is False
        assert result.categories == []
        assert result.scores == {"violence": 0.01}

    async def test_flagged(self, mock_openai) -> None:
        from ai_arch_toolkit.toolkit.moderation._openai import OpenAIModerator

        client = mock_openai.AsyncOpenAI.return_value
        client.moderations.create = AsyncMock(
            return_value=_make_moderation_result(
                flagged=True,
                categories={"violence": True, "hate": False, "harassment": True},
                scores={"violence": 0.95, "hate": 0.02, "harassment": 0.88},
            )
        )

        mod = OpenAIModerator(api_key="test-key")
        result = await mod.moderate("bad content")

        assert result.flagged is True
        assert set(result.categories) == {"violence", "harassment"}
        assert result.scores["violence"] == 0.95
        assert result.raw is not None

    @pytest.mark.parametrize(
        ("failure", "mapped"),
        [
            (_status(openai.RateLimitError, 429), RateLimitError),
            (_status(openai.InternalServerError, 500), APIError),
            (openai.APITimeoutError(request=REQUEST), ProviderTimeout),
            (openai.APIConnectionError(request=REQUEST), TransportError),
            (ValueError("not JSON"), ResponseError),
        ],
    )
    async def test_every_failure_is_a_provider_error(self, mock_openai, failure, mapped) -> None:
        """RC36: a timeout went through the middleware as the SDK's own exception."""
        from ai_arch_toolkit.toolkit.moderation._openai import OpenAIModerator

        client = mock_openai.AsyncOpenAI.return_value
        client.moderations.create = AsyncMock(side_effect=failure)

        with pytest.raises(mapped):
            await OpenAIModerator(api_key="test-key").moderate("text")

    async def test_context_manager(self, mock_openai) -> None:
        from ai_arch_toolkit.toolkit.moderation._openai import OpenAIModerator

        client = mock_openai.AsyncOpenAI.return_value
        client.close = AsyncMock()
        client.moderations.create = AsyncMock(
            return_value=_make_moderation_result(flagged=False, categories={}, scores={})
        )

        mod = OpenAIModerator(api_key="test-key")
        async with mod as m:
            assert m is mod
            await m.moderate("text")  # the client is built on first use (G-17)
        client.close.assert_awaited_once()

    async def test_an_unused_moderator_builds_no_client(self, mock_openai) -> None:
        from ai_arch_toolkit.toolkit.moderation._openai import OpenAIModerator

        async with OpenAIModerator(api_key="test-key"):
            pass

        mock_openai.AsyncOpenAI.assert_not_called()
