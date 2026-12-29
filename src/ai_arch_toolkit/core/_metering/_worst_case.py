"""The most an operation can cost, from its facts alone (D49).

It is the meter's ceiling for a failure the provider may have billed, and the default reservation
of a strict budget. Its rules are bounds, not estimates: the input is measured from the content
(``core/_input_bound.py``) and priced as if all of it were written to a cache, where that costs
more, and each image an image generation asks for is held at a generous allowance.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from ai_arch_toolkit.core._metering._admission import Reservation
from ai_arch_toolkit.core._response import Usage

if TYPE_CHECKING:
    from ai_arch_toolkit.core._metering._operation import OperationRequest
    from ai_arch_toolkit.core._metering._scope import Pricer

__all__ = ["worst_case"]

# For facts written by hand, with a size but no ``input_token_bound``.
CHARS_PER_TOKEN = 4  # English prose; other text takes more tokens
MEDIA_TOKEN_ALLOWANCE = 4000  # input tokens held per image or document part
# Image output tokens held per image asked for when the adapter knows no count for the model, its
# quality and its size (G-40). The dearest published image is 23,719 tokens: a 2880x2880 one on
# gpt-image-2 at "high", or on a GPT Image 2.5 model at "max".
IMAGE_OUTPUT_TOKEN_ALLOWANCE = 24_000


def worst_case(request: OperationRequest, pricer: Pricer) -> Reservation | None:
    """The operation's worst-case tokens and cost at ``pricer``'s prices.

    The input is ``input_token_bound``, the most tokens the content takes, at the dearest of the
    rates it may be billed at: a model with a cache may bill it as written there (a pricer that
    has no price for that holds it as plain input). The output is
    ``declared_max_output_tokens`` plus, per declared image, the tokens its provider publishes for
    it (``declared_image_tokens``) or an allowance.
    ``None`` when nothing bounds it: the pricer cannot price it (it raises, or the cost is
    unknown, as for an unpriced model or a provider-hosted tool), or the request limits no output
    of a model that bills it.
    """
    if request.kind != "llm":
        return _priced(request, Usage(), pricer, 0, 0)
    if request.unlimited_output and _bills_output(request, pricer):
        return None
    input_tokens = _input_tokens(request)
    output_tokens = request.declared_max_output_tokens or 0
    per_image = request.declared_image_tokens
    image_tokens = request.declared_images * (
        per_image if per_image is not None else IMAGE_OUTPUT_TOKEN_ALLOWANCE
    )
    output = Usage(
        output_tokens=output_tokens,
        image_output_tokens=image_tokens,
        image_count=request.declared_images,
    )
    long = input_tokens if request.long_cache_writes else 0
    holds = [
        _priced(request, output + read, pricer, input_tokens, output_tokens + image_tokens)
        for read in (
            Usage(input_tokens=input_tokens),
            Usage(cache_write_tokens=input_tokens, cache_write_1h_tokens=long),
        )
    ]
    if holds[0] is None:
        return None
    return max((hold for hold in holds if hold is not None), key=lambda hold: hold.cost)


def _input_tokens(request: OperationRequest) -> int:
    if request.input_token_bound is not None:
        return request.input_token_bound
    text = math.ceil((request.content_size_hint or 0) / CHARS_PER_TOKEN)
    return text + request.non_text_parts * MEDIA_TOKEN_ALLOWANCE


def _bills_output(request: OperationRequest, pricer: Pricer) -> bool:
    """Whether output costs anything: a local model registered at zero needs no limit."""
    none = _priced(request, Usage(), pricer, 0, 0)
    some = _priced(request, Usage(output_tokens=1_000_000), pricer, 0, 0)
    return none is None or some is None or some.cost != none.cost


def _priced(
    request: OperationRequest,
    usage: Usage,
    pricer: Pricer,
    input_tokens: int,
    output_tokens: int,
) -> Reservation | None:
    try:
        cost = pricer.price(request, usage)
    except Exception:
        return None
    if cost.kind == "unknown" or cost.amount is None:
        return None
    return Reservation(input_tokens=input_tokens, output_tokens=output_tokens, cost=cost.amount)
