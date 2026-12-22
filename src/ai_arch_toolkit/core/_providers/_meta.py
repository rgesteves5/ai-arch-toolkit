"""Meta provider — Muse Spark over the Meta Model API's Responses surface.

Meta ships no SDK of its own: its documentation points OpenAI-format clients at
``https://api.meta.ai/v1``. This adapter drives the official ``openai`` SDK's Responses API, the
surface Meta recommends for agents because it is the only OpenAI-compatible one that carries the
model's reasoning across tool turns (Chat Completions redacts it).

What belongs to the Responses API (input items and the replay of ``_raw``, tools, assembly,
streams, failures) lives in ``_responses.py``. This module holds what is Meta's: the host and the
client, the efforts, the error codes, ``tool_choice`` only ``auto``, function tools without
``strict``, the hosted ``web_search``, and Muse Image's rules on the Images API
(``_openai_images.py``).
"""

from __future__ import annotations

import dataclasses
import warnings
from typing import Any, cast

from ai_arch_toolkit.core._exceptions import RequestError
from ai_arch_toolkit.core._images import ImageRequest
from ai_arch_toolkit.core._middleware import Request
from ai_arch_toolkit.core._model_id import lookup
from ai_arch_toolkit.core._providers import OWN_BASE_URLS
from ai_arch_toolkit.core._providers._base import (
    DRAWS_ONLY,
    DRAWS_WITHOUT_TOOLS,
    AdapterFacts,
    Options,
    Prepared,
    ordered_efforts,
    parse_options,
)
from ai_arch_toolkit.core._providers._imports import require_sdk

with require_sdk("meta"):
    import openai
    from openai.types.responses import ResponseInputItemParam
    from openai.types.shared.reasoning_effort import ReasoningEffort
    from openai.types.shared_params import Reasoning

    from ai_arch_toolkit.core._providers._openai_images import (
        GPT_IMAGE_SIZES,
        ImageModel,
        ImagesCall,
        SizeLimits,
        images_call,
    )
    from ai_arch_toolkit.core._providers._responses import (
        Params,
        ResponsesProfile,
        ResponsesProvider,
        http_client,
        input_items,
        request_params,
    )

# Parameters forwarded to ``responses.create()`` as given (``max_tokens`` is renamed).
_FORWARDED = frozenset(
    {
        "temperature",
        "top_p",
        "max_tokens",
        "parallel_tool_calls",
        "prompt_cache_key",
        "safety_identifier",
    }
)

# The Muse models' reasoning efforts (https://dev.meta.ai/docs/reasoning): "max" from
# muse-spark-1.3 on, not on the older models; a newer model gets them all, as muse-wonder-1.0,
# muse-ember-1.0 and muse-ember-1.1 do (they default to "max", Muse Spark to "high").
# "none" is not among them: every Muse model always reasons and answers it with a 400.
_EFFORTS = frozenset({"minimal", "low", "medium", "high", "xhigh", "max"})
_MODEL_EFFORTS: dict[str, frozenset[str]] = dict.fromkeys(
    ("muse-spark-1.2", "muse-spark-1.1"), _EFFORTS - {"max"}
)

# Meta's error codes and their HTTP statuses (https://dev.meta.ai/docs/error-handling). A failure
# inside a response or a stream carries only its code; "server_error" is the Responses API's code
# for the failure Meta answers with a 500 of type server_error. A 400 and a 500 both come with no
# code: an unknown or missing code gets no status.
_CODE_STATUS: dict[str, int] = {
    "invalid_api_key": 401,
    "billing_not_configured": 402,
    "model_not_found": 404,
    "file_not_found": 404,
    "payload_too_large": 413,
    "rate_limit_exceeded": 429,
    "server_error": 500,
    "server_shutting_down": 503,
    "service_overloaded": 503,
    "backend_unavailable": 503,
    "gateway_timeout": 504,
}

# Meta serves three families of reasoning models, Muse Spark (D14), Muse Wonder and Muse Ember
# (https://dev.meta.ai/docs/muse-wonder, https://dev.meta.ai/docs/muse-ember), and an image
# model (D46). A turn's reasoning is replayed only within its family.
_MUSE_SPARK = "muse-spark"

# Muse Image 1 on the Images API (https://dev.meta.ai/docs/image-generation): up to 10 images, no
# quality, and a size that sets only the aspect ratio (live: 1024x1024 gives 1600x1600, 1024x1792
# gives 1152x2016; I01 check 7). One input image per edit: Meta wants several as image[0],
# image[1]…, and the SDK names them image[] (live, I03). It bills a flat price per image
# (https://dev.meta.ai/docs/pricing-rate-limits).
_MUSE_IMAGE = ImageModel(
    sizes=dataclasses.replace(GPT_IMAGE_SIZES, resolutions=frozenset()),
    max_images=10,
    max_inputs=1,
    per_image=True,
)
# Muse Image 2 (https://dev.meta.ai/docs/muse-image, read 2026-12-22): "any aspect ratio from 1:4
# to 4:1", "262,144 to 4,608,000" pixels, drawn exactly as asked; up to 10 input images, named
# image[0], image[1]… (the guide passes the SDK a list, whose image[] answers 400; live
# 2026-12-22); the same flat price. "Muse Image 2 isn't available on the Responses API or Chat
# Completions". An unlisted muse-image- id takes its rules.
_MUSE_IMAGE_2 = ImageModel(
    sizes=SizeLimits(
        resolutions=frozenset({"512", "1K", "2K"}),
        min_pixels=262_144,
        max_pixels=4_608_000,
        max_ratio=4.0,
    ),
    max_images=10,
    max_inputs=10,
    per_image=True,
    indexed_inputs=True,
)
_IMAGE_MODELS = {"muse-image-1.0": _MUSE_IMAGE}
_IMAGE_FAMILIES = {"muse-image-": _MUSE_IMAGE_2}

_PROFILE = ResponsesProfile(
    provider="Meta",
    families={
        "muse-spark-": _MUSE_SPARK,
        "muse-wonder-": "muse-wonder",
        "muse-ember-": "muse-ember",
        "muse-image-": "muse-image",
    },
    # Stateless requests get the encrypted reasoning back only when they ask for it (D12).
    include=("reasoning.encrypted_content",),
    # Only "auto" exists: "none" is sent as no tools, a forced choice is refused (D13).
    takes_tool_choice=False,
    # Meta constrains decoding either way; strict: true refuses plain Pydantic schemas (D13).
    function_strict=None,
    output_strict=False,
    hosted_tools={"web_search": {"type": "web_search"}},
    codes=_CODE_STATUS,
)


def _image_rules_of(model: str) -> ImageModel | None:
    found = lookup(model, _IMAGE_MODELS, _IMAGE_FAMILIES)
    return found.value if found is not None else None


def _draws_in_chat(model: str) -> bool:
    """Whether an image model also draws on the Responses API: Muse Image 1 only."""
    return lookup(model, _IMAGE_MODELS) is not None


def _efforts_of(model: str) -> frozenset[str]:
    found = lookup(model, _MODEL_EFFORTS)
    return found.value if found is not None else _EFFORTS


def _input_items(
    messages: list[dict[str, Any]], model: str = "muse-spark"
) -> list[ResponseInputItemParam]:
    """Responses input items for a Meta request of ``model``.

    A turn goes back whole when a model of the request's family produced it: any Muse Spark for
    a Muse Spark request (one family, whichever model it names), Muse Image for Muse Image, its
    drawn images by reference (I01 check 7).
    """
    return input_items(messages, _PROFILE, _PROFILE.family(model))


class MetaProvider(ResponsesProvider):
    """Meta Model API provider (Muse Spark) via the ``openai`` SDK's Responses API."""

    def __init__(
        self,
        model: str,
        api_key: str,
        *,
        base_url: str | None = None,
        timeout: float | None = None,
    ) -> None:
        # Retry ownership belongs to LLM(RetryConfig(...)): hidden SDK retries
        # would be neither metered nor represented in Response.attempts.
        client_kwargs: dict[str, Any] = {
            "api_key": api_key,
            "base_url": base_url or OWN_BASE_URLS["meta"],
            "max_retries": 0,
        }
        if timeout is not None:
            client_kwargs["timeout"] = timeout

        def _new_client() -> openai.AsyncOpenAI:
            client = openai.AsyncOpenAI(**client_kwargs, http_client=http_client())
            # The SDK reads OPENAI_ORG_ID / OPENAI_PROJECT_ID from the environment and sends them
            # as headers; they identify an OpenAI account and must not reach Meta.
            client.organization = None
            client.project = None
            return client

        super().__init__(model, _PROFILE, _new_client)

    # ------------------------------------------------------------------
    # The contract (the I/O, the usage and the errors are the Responses core's)
    # ------------------------------------------------------------------

    def _image_rules(self) -> ImageModel | None:
        return _image_rules_of(self._model)

    @classmethod
    def model_facts(cls, model: str) -> AdapterFacts:
        """Muse Image takes no tools, and only its first version a chat; Muse Spark gets the
        profile's facts (only ``auto``, and ``none`` sent as no tools) and its efforts, without
        ``"none"``: it always reasons (D13)."""
        if _image_rules_of(model) is not None:
            return DRAWS_WITHOUT_TOOLS if _draws_in_chat(model) else DRAWS_ONLY
        efforts = _efforts_of(model)
        return dataclasses.replace(
            _PROFILE.facts(),
            thinking_mode="optional" if "none" in efforts else "always",
            thinking_efforts=ordered_efforts(efforts),
        )

    def prepare(self, request: Request) -> Prepared[Params]:
        if self._image_rules() is not None:
            if not _draws_in_chat(self._model):
                raise RequestError(f"{self._model} is an image model: call generate_image()")
            if request.tools:
                # "image_generation is the only tool the model accepts" (image-generation guide).
                raise RequestError(f"{self._model} draws images and takes no tools")
        options = parse_options(request.kwargs, _FORWARDED, "Meta")
        items = _input_items(request.messages, self._model)
        reasoning = self._reasoning(options)
        params = request_params(
            self._profile,
            self._model,
            items,
            system=request.system,
            tools=request.tools,
            options=options,
        )
        if reasoning:
            params["reasoning"] = reasoning
        return Prepared(params, output_schema=options.output_schema)

    def image_token_bound(self, image: ImageRequest) -> int | None:
        """Muse Image bills a flat price per image, no tokens
        (https://dev.meta.ai/docs/pricing-rate-limits)."""
        return 0 if self._image_rules() is not None else None

    def prepare_image(self, request: Request) -> ImagesCall:
        """An image generation on Meta's Images API: an edit when it has input images."""
        rules = self._image_rules()
        if rules is None:
            raise RequestError(
                f"{self._model} is not an image model; generate_image takes muse-image-2.0"
            )
        return images_call(self._model, request, rules)

    def _reasoning(self, options: Options) -> Reasoning:
        """Muse Spark always reasons (D13): the effort applies on its own, and thinking asks for
        a summary. Meta rejects logprobs from a reasoning model (https://dev.meta.ai/docs/reasoning).
        """
        if options.logprobs:
            raise RequestError(f"{self._model} reasons: Meta returns no logprobs")
        if options.thinking_budget:
            warnings.warn(
                "thinking_budget is not supported by Meta (Muse Spark takes thinking_effort), "
                "ignoring",
                stacklevel=5,
            )
        reasoning: Reasoning = {}
        effort = options.thinking_effort
        if effort is not None:
            efforts = _efforts_of(self._model)
            if effort not in efforts:
                raise RequestError(
                    f"{self._model} takes thinking_effort in {sorted(efforts)}, not {effort!r}"
                )
            reasoning["effort"] = cast("ReasoningEffort", effort)
        if options.thinking:
            reasoning["summary"] = "auto"
        return reasoning

    async def count_tokens(
        self,
        messages: list[dict[str, Any]],
        *,
        system: str | None = None,
        tools: list[dict[str, Any]] | None = None,
    ) -> int:
        """Count input tokens with Meta's ``POST /v1/responses/input_tokens``."""
        return await self._count_input_tokens(_input_items(messages, self._model), system, tools)
