"""An open-weight fallback whose name starts like OpenAI's own stays on the parent's server."""

from __future__ import annotations

import pytest

from ai_arch_toolkit import LLM
from ai_arch_toolkit.core import model_catalog, resolve_provider_name

LOCAL = "http://localhost:11434/v1"
OPENAI = "https://api.openai.com/v1/"


@pytest.fixture(autouse=True)
def _cloud_key(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "a-cloud-key")


def _fallback(parent: LLM) -> tuple[str, str]:
    client = parent._fallbacks[0]._provider._client
    return str(client.base_url), client.api_key


@pytest.mark.parametrize("model", ["gpt-oss", "gpt-oss:20b", "gpt-oss-120b"])
def test_it_uses_the_parents_server_and_key(model):
    url, key = _fallback(LLM("qwen3:8b", base_url=LOCAL, fallback=model))
    assert url.startswith(LOCAL) and key != "a-cloud-key"
    gateway = LLM("qwen", base_url="https://api.groq.com/openai/v1", api_key="g", fallback=model)
    assert _fallback(gateway) == ("https://api.groq.com/openai/v1/", "g")


@pytest.mark.parametrize("model", ["gpt-4o", "gpt-6-luna", "gpt-5-nano", "chat-latest", "o3"])
def test_a_hosted_model_still_fails_over_to_its_cloud(model):
    assert _fallback(LLM("qwen3:8b", base_url=LOCAL, fallback=model)) == (OPENAI, "a-cloud-key")


def test_nothing_else_about_the_name_changes():
    assert _fallback(LLM("gpt-4o", fallback="gpt-oss-120b")) == (OPENAI, "a-cloud-key")
    assert resolve_provider_name("gpt-oss:20b") == "openai"
    assert model_catalog.get("gpt-oss:20b") is not None
    assert str(LLM("gpt-oss:20b", base_url=LOCAL)._provider._client.base_url).startswith(LOCAL)


def test_a_fallback_built_by_hand_is_left_alone():
    backup = LLM("gpt-oss:20b", base_url=LOCAL)
    assert LLM("gpt-4o", fallback=backup)._fallbacks == [backup]
