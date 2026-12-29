"""The openai SDK's errors as the toolkit's, for all that calls it: the Responses and Chat
Completions adapters, and the moderation endpoint."""

from __future__ import annotations

from ai_arch_toolkit.core._exceptions import APIError, ProviderError, RateLimitError
from ai_arch_toolkit.core._providers._base import _parse_retry_after, transport_error
from ai_arch_toolkit.core._providers._imports import require_sdk

with require_sdk("openai"):  # the meta extra installs the same package
    import httpx2  # the openai SDK's transport
    import openai

# The connection was never open, so the request never left.
_NOT_SENT = (httpx2.ConnectError, httpx2.ConnectTimeout, httpx2.PoolTimeout)
_TIMEOUTS = (httpx2.TimeoutException, openai.APITimeoutError)


def map_error(exc: Exception) -> ProviderError | None:
    """An error status or a failed connection; ``None`` for anything else (an error inside a
    stream, an answer that could not be read), which each caller reads its own way."""
    if isinstance(exc, openai.RateLimitError):
        retry_after = _parse_retry_after(exc.response.headers.get("retry-after"))
        return RateLimitError(exc.response.status_code, str(exc.body), retry_after=retry_after)
    if isinstance(exc, openai.APIStatusError):
        return APIError(exc.response.status_code, str(exc.body))
    if isinstance(exc, openai.APIConnectionError):
        return transport_error(exc.__cause__ or exc, not_sent=_NOT_SENT, timeouts=_TIMEOUTS)
    if isinstance(exc, httpx2.TransportError):  # raised while reading a stream
        return transport_error(exc, not_sent=_NOT_SENT, timeouts=_TIMEOUTS)
    return None
