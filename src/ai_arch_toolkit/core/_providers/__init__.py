"""Provider registry — maps model strings to provider instances."""

from __future__ import annotations

import logging
import os
import warnings
from collections.abc import Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

from ai_arch_toolkit.core._model_id import family, lookup

if TYPE_CHECKING:
    from ai_arch_toolkit.core._providers._base import BaseProvider

__all__ = [
    "MODEL_IDS",
    "MODEL_PREFIXES",
    "create_provider",
    "is_local_url",
    "resolve_provider_name",
]

logger = logging.getLogger(__name__)

_MODEL_PREFIXES: dict[str, str] = {
    "claude-": "anthropic",
    "gpt-": "openai",
    "chat-": "openai",
    "chatgpt-image-": "openai",  # chatgpt-image-latest, a GPT Image model (D46)
    "o1-": "openai",
    "o3-": "openai",
    "o4-": "openai",
    "grok-": "xai",
    "gemini-": "gemini",
    # Only the hosted Muse families (Spark, Wonder, Ember): self-hosted Muse Glimmer runs on local
    # OpenAI-compatible servers and must keep reaching the base_url fallback.
    "muse-spark-": "meta",
    "muse-wonder-": "meta",
    "muse-ember-": "meta",
    "muse-image-": "meta",  # Meta's image model, on its Images API (D46)
}

_MODEL_IDS: dict[str, str] = {
    "o1": "openai",
    "o3": "openai",
    "o4": "openai",
}

# Open-weight families whose name starts like a hosted one: OpenAI's API does not serve gpt-oss,
# which people run on OpenAI-compatible servers of their own.
_OPEN_WEIGHTS: dict[str, str] = {"gpt-oss": "openai"}

# Derived from the routing table so it can never drift from what create_provider builds.
_PROVIDER_NAMES: frozenset[str] = frozenset(_MODEL_PREFIXES.values())

# The routing tables, read-only, for an app that shows or checks them (G-14): views of the ones
# create_provider routes by, so they cannot drift from it.
MODEL_PREFIXES: Mapping[str, str] = MappingProxyType(_MODEL_PREFIXES)
"""Model id prefix → provider name (``"claude-"`` → ``"anthropic"``)."""
MODEL_IDS: Mapping[str, str] = MappingProxyType(_MODEL_IDS)
"""Model ids matched whole → provider name (``"o3"`` → ``"openai"``)."""

# Loopback hosts run on the user's own machine — no auth, key is optional.
_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "0.0.0.0"})

# Local OpenAI-compatible servers (Ollama, LM Studio, vLLM) ignore Authorization.
_PLACEHOLDER_KEY = "not-needed"

# Each provider's own API: where a request goes when no base_url is given, passed to the SDK
# explicitly. Left out, the SDKs read the endpoint from the environment (OPENAI_BASE_URL,
# ANTHROPIC_BASE_URL, GOOGLE_GEMINI_BASE_URL) and would send the key there (D48). xAI's SDK
# connects to its own fixed host.
OWN_BASE_URLS: dict[str, str] = {
    "anthropic": "https://api.anthropic.com",
    "openai": "https://api.openai.com/v1",
    "gemini": "https://generativelanguage.googleapis.com/",
    "meta": "https://api.meta.ai/v1",
}

# The only hosts a key read from the environment is sent to. Any other remote base_url (a gateway,
# a proxy, another vendor's OpenAI-compatible server) must be given its key with api_key=.
_OWN_HOSTS: dict[str, str] = {
    name: host for name, url in OWN_BASE_URLS.items() if (host := urlsplit(url).hostname)
}


def _match_provider(model: str) -> str | None:
    """Map a model id to a provider name by its id or family, or None."""
    found = lookup(model, _MODEL_IDS, _MODEL_PREFIXES)
    return found.value if found is not None else None


def is_open_weight(model: str) -> bool:
    """Whether ``model``, whose name routes to a hosted provider, runs on servers people keep."""
    return family(model, _OPEN_WEIGHTS) is not None


def _unknown_model_error(model: str) -> ValueError:
    return ValueError(
        f"Cannot detect provider for model {model!r}. "
        f"Known model IDs: {sorted(_MODEL_IDS)}. Known prefixes: {sorted(_MODEL_PREFIXES)}. "
        "For local or OpenAI-compatible servers, pass provider='openai' and/or base_url=."
    )


def _detect_provider(model: str) -> str:
    """Map a model string to a provider name via prefix matching."""
    if provider := _match_provider(model):
        return provider
    raise _unknown_model_error(model)


def is_local_url(base_url: str | None) -> bool:
    """Whether ``base_url`` points at a loopback host, a server on this machine.

    Such a server needs no API key, and no key from the environment is sent to it: ``localhost``,
    ``127.0.0.0/8``, ``::1``, ``0.0.0.0`` and any ``*.localhost`` name.
    """
    if not base_url:
        return False
    host = urlsplit(base_url).hostname
    if not host:
        return False
    return host in _LOOPBACK_HOSTS or host.startswith("127.") or host.endswith(".localhost")


def _env_var_names(env_var: str | tuple[str, ...]) -> tuple[str, ...]:
    if isinstance(env_var, str):
        return (env_var,)
    return env_var


def _format_env_var_names(names: tuple[str, ...]) -> str:
    if len(names) == 1:
        return f"the {names[0]} environment variable"
    return "one of the " + ", ".join(names[:-1]) + f", or {names[-1]} environment variables"


def _resolve_key(
    env_var: str | tuple[str, ...],
    api_key: str | None,
    *,
    local: bool = False,
    base_url: str | None = None,
    own_host: str | None = None,
) -> str:
    """Resolve an API key, preferring an explicit one, then env vars in order.

    For a local (loopback) server the env var is **not** consulted — a real
    cloud key is never sent to localhost — and a placeholder is used when no
    key is passed explicitly. Nor is it for a remote ``base_url`` whose host is
    not ``own_host``, the provider's API: that endpoint needs ``api_key=``, so
    a provider key never reaches a gateway or another vendor unasked.
    """
    if api_key:
        return api_key
    if local:
        return _PLACEHOLDER_KEY
    names = _env_var_names(env_var)
    host = urlsplit(base_url).hostname if base_url else None
    if own_host is not None and base_url and host != own_host:
        raise ValueError(
            f"No API key provided for base_url host {host!r}. Pass api_key= explicitly: "
            f"{' / '.join(names)} from the environment is only sent to {own_host}."
        )
    for name in names:
        if key := os.environ.get(name, ""):
            return key
    raise ValueError(f"No API key provided. Pass api_key= or set {_format_env_var_names(names)}.")


def _openai_by_host(
    model: str, api_key: str, *, base_url: str | None, timeout: float | None
) -> BaseProvider:
    """OpenAI's own host speaks the Responses API (D43); any other host is an OpenAI-compatible
    server, on Chat Completions."""
    if base_url is None or urlsplit(base_url).hostname == _OWN_HOSTS["openai"]:
        from ai_arch_toolkit.core._providers._openai import OpenAIProvider

        return OpenAIProvider(model, api_key, base_url=base_url, timeout=timeout)
    from ai_arch_toolkit.core._providers._openai_compatible import OpenAICompatibleProvider

    return OpenAICompatibleProvider(model, api_key, base_url=base_url, timeout=timeout)


def resolve_provider_name(
    model: str,
    *,
    provider: str | None = None,
    base_url: str | None = None,
) -> str:
    """Return the name of the adapter ``create_provider`` builds for *model*.

    Routing precedence: an explicit ``provider`` wins; otherwise the model ID or
    prefix is matched; otherwise an unknown model with ``base_url`` set routes to
    the OpenAI-compatible adapter.

    Raises:
        ValueError: ``provider`` is not a known adapter, or the model is not
            recognized and no ``base_url`` is set.
    """
    if provider is not None:
        if provider not in _PROVIDER_NAMES:
            raise ValueError(
                f"Unknown provider {provider!r}. Valid providers: {sorted(_PROVIDER_NAMES)}"
            )
        return provider
    if matched := _match_provider(model):
        return matched
    if base_url:
        logger.debug(
            "Unknown model %r with base_url set; routing to OpenAI-compatible provider", model
        )
        return "openai"
    raise _unknown_model_error(model)


def create_provider(
    model: str,
    *,
    provider: str | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
    timeout: float | None = None,
) -> BaseProvider:
    """Create a provider instance from a model string.

    Routing precedence: an explicit ``provider`` wins; otherwise the model
    prefix is matched (``claude-`` → Anthropic, ``gpt-``/``chat-``/``o1-`` →
    OpenAI, ``grok-`` → xAI, ``gemini-`` → Gemini, ``muse-spark-``/``muse-wonder-``/
    ``muse-ember-``/``muse-image-`` → Meta);
    otherwise an unknown model with ``base_url`` set falls back to the
    OpenAI-compatible adapter (Ollama, LM Studio, vLLM). Within ``openai``, the
    host decides the API: OpenAI's own (no ``base_url``, or ``api.openai.com``)
    is served through the Responses API, any other through Chat Completions,
    with no OpenAI model rule. The API key is required
    unless ``base_url`` points at a loopback host (localhost), where local servers
    ignore it. A key from the environment only goes to the provider's own API
    host; a remote ``base_url`` elsewhere needs ``api_key=``. No endpoint is read
    from the environment: without ``base_url``, every adapter sends to its
    provider's own API (D48).

    Args:
        provider: Force a specific provider, bypassing prefix detection.
            One of ``anthropic``, ``openai``, ``xai``, ``gemini``, ``meta``.
        base_url: Override the endpoint. The Anthropic, OpenAI and Meta adapters
            honor it; xAI and Gemini ignore it with a warning.
    """
    base_url = base_url or None  # normalize "" so it never masks the key check
    local = is_local_url(base_url)
    name = resolve_provider_name(model, provider=provider, base_url=base_url)

    if name == "anthropic":
        from ai_arch_toolkit.core._providers._anthropic import AnthropicProvider

        return AnthropicProvider(
            model,
            _resolve_key(
                "ANTHROPIC_API_KEY",
                api_key,
                local=local,
                base_url=base_url,
                own_host=_OWN_HOSTS[name],
            ),
            base_url=base_url,
            timeout=timeout,
        )

    if name == "openai":
        key = _resolve_key(
            "OPENAI_API_KEY", api_key, local=local, base_url=base_url, own_host=_OWN_HOSTS[name]
        )
        return _openai_by_host(model, key, base_url=base_url, timeout=timeout)

    if name == "xai":
        from ai_arch_toolkit.core._providers._xai import XAIProvider

        if base_url:
            warnings.warn(f"base_url is not supported by {name} provider, ignoring", stacklevel=2)
        return XAIProvider(
            model,
            _resolve_key("XAI_API_KEY", api_key),
            timeout=timeout,
        )

    if name == "gemini":
        from ai_arch_toolkit.core._providers._gemini import GeminiProvider

        if base_url:
            warnings.warn(f"base_url is not supported by {name} provider, ignoring", stacklevel=2)
        return GeminiProvider(
            model,
            _resolve_key(("GOOGLE_API_KEY", "GEMINI_API_KEY"), api_key),
            timeout=timeout,
        )

    if name == "meta":
        from ai_arch_toolkit.core._providers._meta import MetaProvider

        # MODEL_API_KEY is Meta's own variable; OPENAI_API_KEY must never reach Meta.
        return MetaProvider(
            model,
            _resolve_key(
                "MODEL_API_KEY",
                api_key,
                local=local,
                base_url=base_url,
                own_host=_OWN_HOSTS[name],
            ),
            base_url=base_url,
            timeout=timeout,
        )

    raise NotImplementedError(f"Provider {name!r} is not yet implemented.")
