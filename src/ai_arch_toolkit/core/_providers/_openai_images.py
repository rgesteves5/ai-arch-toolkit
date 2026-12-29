"""The Images API of the ``openai`` SDK, shared by OpenAI's and Meta's adapters (D46, D47).

``POST /v1/images/generations`` draws from a prompt, ``POST /v1/images/edits`` from a prompt and
input images (https://developers.openai.com/api/reference/resources/images). Meta serves both for
Muse Image (https://dev.meta.ai/docs/muse-image). Each adapter keeps its image models' rules as
:class:`ImageModel` entries; this module turns the portable options into the SDK's request and
reads the answer.
"""

from __future__ import annotations

import base64
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal, cast

from ai_arch_toolkit.core._exceptions import RequestError
from ai_arch_toolkit.core._images import ImageRequest
from ai_arch_toolkit.core._middleware import Request
from ai_arch_toolkit.core._parts import image_media_type, media_bytes, media_type
from ai_arch_toolkit.core._providers._base import image_prompt
from ai_arch_toolkit.core._providers._imports import require_sdk
from ai_arch_toolkit.core._response import GeneratedImage, Response, Usage

with require_sdk("openai"):
    import openai
    from openai.types import ImagesResponse
    from openai.types.image_edit_params import ImageEditParamsNonStreaming
    from openai.types.image_generate_params import ImageGenerateParamsNonStreaming

# Every size is sent in steps of 16 pixels, which OpenAI requires and Meta counts in.
_STEP = 16

# A resolution class is the area of a square with that edge, as Gemini sizes its "1K", "2K" and
# "4K" images (https://ai.google.dev/gemini-api/docs/generate-content/image-generation).
_EDGES = {"512": 512, "1K": 1024, "2K": 2048, "4K": 4096, "8K": 8192}

type ImagesParams = ImageGenerateParamsNonStreaming | ImageEditParamsNonStreaming


@dataclass(frozen=True, slots=True, kw_only=True)
class SizeLimits:
    """The ``WIDTHxHEIGHT`` sizes a model draws.

    Attributes:
        resolutions: The portable resolution classes it draws; empty for a model that reads only
            the aspect ratio of the size.
        min_pixels: The fewest pixels an image has.
        max_pixels: The most; a class above it is drawn at it.
        max_ratio: How many times longer than the other an edge may be.
        max_edge: The longest edge, where the provider sets one.
    """

    resolutions: frozenset[str]
    min_pixels: int
    max_pixels: int
    max_ratio: float
    max_edge: int | None = None


# gpt-image-2 and later take any WIDTHxHEIGHT: "Width and height must both be divisible by 16 and
# the requested aspect ratio must be between 1:3 and 3:1 ... the maximum supported resolution is
# 3840x2160", with a total of 655,360 to 8,294,400 pixels
# (https://developers.openai.com/api/docs/guides/image-generation).
GPT_IMAGE_SIZES = SizeLimits(
    resolutions=frozenset({"1K", "2K", "4K"}),
    min_pixels=655_360,
    max_pixels=8_294_400,
    max_ratio=3.0,
    max_edge=3840,
)


@dataclass(frozen=True, slots=True)
class TileTokens:
    """The image output tokens of one image on gpt-image-2 and later, by OpenAI's calculator
    (https://developers.openai.com/api/docs/guides/image-generation, "GPT Image 2.5 and GPT Image
    2 output tokens"): the image is a grid of ``tiles[quality]`` tiles on its long edge and as
    many on its short edge as its ratio gives, and each tile costs more as the image has more
    pixels."""

    tiles: Mapping[str, int]

    def count(self, quality: str, size: str | None) -> int:
        """One image's tokens at ``quality`` and ``size`` (``None``: the model's choice, whose
        most is the largest square)."""
        long_tiles = self.tiles[quality]
        if size is None:
            short_tiles, pixels = long_tiles, GPT_IMAGE_SIZES.max_pixels
        else:
            width, height = (int(edge) for edge in size.split("x"))
            # The calculator's own arithmetic: tiles over the ratio, a half to the even tile.
            short_tiles = round(long_tiles / (max(width, height) / min(width, height)))
            pixels = width * height
        return -(-long_tiles * short_tiles * (2_000_000 + pixels) // 4_000_000)


@dataclass(frozen=True, slots=True, kw_only=True)
class ImageModel:
    """What one image model takes on the Images API.

    Attributes:
        sizes: The sizes it draws.
        qualities: The quality levels it takes; empty when it takes none.
        max_images: The most images one request returns (``n``).
        max_inputs: The most input images an edit takes.
        tokens: The image output tokens one image costs, by quality and size; ``None`` for a
            model billed per image.
        per_image: Whether the provider bills it per image: the images drawn are then its usage,
            even in an answer that reports no tokens.
        indexed_inputs: Whether several input images go as ``image[0]``, ``image[1]``… (Meta),
            not all as ``image[]``, the SDK's name for them.
    """

    sizes: SizeLimits
    qualities: frozenset[str] = frozenset()
    max_images: int = 10
    max_inputs: int = 16
    tokens: TileTokens | None = None
    per_image: bool = False
    indexed_inputs: bool = False


def image_token_bound(options: ImageRequest, rules: ImageModel) -> int | None:
    """The most image output tokens one image of ``options`` costs (G-40): at its quality and the
    size it is sent at, or the dearest where it leaves the choice to the model (no quality, or
    ``"auto"``, whose count OpenAI does not publish). ``None`` without published counts."""
    if rules.tokens is None:
        return None
    size = image_size(options, rules)
    priced = rules.tokens.tiles
    quality = options.quality
    qualities = [quality] if quality is not None and quality in priced else list(priced)
    return max(rules.tokens.count(level, size) for level in qualities)


@dataclass(frozen=True, slots=True)
class ImagesCall:
    """An Images API request: an edit when it carries input images, else a generation. Several
    images may have to go ``indexed`` (:attr:`ImageModel.indexed_inputs`)."""

    params: ImagesParams
    edit: bool
    indexed: bool = False


def _rounded(value: float) -> int:
    return max(_STEP, round(value / _STEP) * _STEP)


def image_size(options: ImageRequest, rules: ImageModel) -> str | None:
    """The ``size`` for the request's aspect ratio and resolution, or ``None`` for the model's
    own choice (neither asked): the area of the resolution class, within the model's limits."""
    if options.aspect_ratio is None and options.resolution is None:
        return None
    limits = rules.sizes
    ratio, resolution = options.ratio or 1.0, options.resolution
    if resolution is not None and resolution not in limits.resolutions:
        if not limits.resolutions:
            raise RequestError("this model takes no resolution, only an aspect ratio")
        raise RequestError(
            f"this model takes resolution in {sorted(limits.resolutions)}, not {resolution!r}"
        )
    if not 1 / limits.max_ratio <= ratio <= limits.max_ratio:
        most = f"{limits.max_ratio:g}"
        raise RequestError(f"the aspect ratio must be between 1:{most} and {most}:1 on this model")
    pixels = min(_EDGES[resolution or "1K"] ** 2, limits.max_pixels)
    width, height = math.sqrt(pixels * ratio), math.sqrt(pixels / ratio)
    scale = min(1.0, limits.max_edge / max(width, height)) if limits.max_edge else 1.0
    w, h = _rounded(width * scale), _rounded(height * scale)
    # Rounding can step past a limit; the way back moves the edge that keeps the ratio closer.
    while w * h > limits.max_pixels:
        w, h = _closer(ratio, limits, (w - _STEP, h), (w, h - _STEP))
    while w * h < limits.min_pixels:
        w, h = _closer(ratio, limits, (w + _STEP, h), (w, h + _STEP))
    return f"{w}x{h}"


def _closer(
    ratio: float, limits: SizeLimits, one: tuple[int, int], other: tuple[int, int]
) -> tuple[int, int]:
    """The size whose ratio is closer to ``ratio``, of those within the model's."""

    def distance(size: tuple[int, int]) -> tuple[bool, float]:
        width, height = size
        beyond = max(width, height) > limits.max_ratio * min(width, height)
        return beyond, abs(math.log(width / height / ratio))

    return min(one, other, key=distance)


def images_call(model: str, request: Request, rules: ImageModel) -> ImagesCall:
    """The Images API request for an image generation, checked against the model's rules."""
    options = request.image
    assert options is not None  # prepare_image is only called for image generations
    prompt, inputs = image_prompt(request)
    if options.n > rules.max_images:
        raise RequestError(f"{model} returns at most {rules.max_images} images, not {options.n}")
    if len(inputs) > rules.max_inputs:
        raise RequestError(f"{model} edits at most {rules.max_inputs} input images")
    if options.quality is not None and options.quality not in rules.qualities:
        takes = f"quality in {sorted(rules.qualities)}" if rules.qualities else "no quality"
        raise RequestError(f"{model} takes {takes}, not {options.quality!r}")
    params: ImageGenerateParamsNonStreaming = {"model": model, "prompt": prompt}
    if options.n != 1:
        params["n"] = options.n
    if (size := image_size(options, rules)) is not None:
        params["size"] = size
    if options.quality is not None:
        params["quality"] = cast("Literal['low']", options.quality)
    if options.output_format is not None:
        params["output_format"] = options.output_format
    if not inputs:
        return ImagesCall(params, edit=False)
    files = [
        (f"image-{index}", media_bytes(part), media_type(part))
        for index, part in enumerate(inputs)
    ]
    # One image goes as one file: the SDK names a list's files "image[]", which Meta refuses
    # ("use image[N] with indices numbered consecutively from 0"; live, I03).
    several = len(files) > 1
    edit = cast("ImageEditParamsNonStreaming", {**params, "image": files if several else files[0]})
    return ImagesCall(edit, edit=True, indexed=several and rules.indexed_inputs)


async def send_images(client: openai.AsyncOpenAI, call: ImagesCall) -> ImagesResponse:
    if not call.edit:
        params = cast("ImageGenerateParamsNonStreaming", call.params)
        return await client.images.generate(**params)
    if not call.indexed:
        return await client.images.edit(**cast("ImageEditParamsNonStreaming", call.params))
    # ``images.edit`` cannot name the files otherwise, so the request it would send goes through
    # the client's own ``post``.
    fields = dict(call.params)
    files = cast("list[tuple[str, bytes, str]]", fields.pop("image"))
    return await client.post(
        "/images/edits",
        cast_to=ImagesResponse,
        body=fields,
        files=[(f"image[{index}]", file) for index, file in enumerate(files)],
        options={"headers": {"Content-Type": "multipart/form-data"}},
    )


def images_response(final: ImagesResponse, model: str) -> Response:
    """The ``Response`` for an Images API answer: its images, as bytes with their type."""
    declared = f"image/{final.output_format}" if final.output_format else None
    images = []
    for item in final.data or []:
        if not item.b64_json:
            continue
        data = base64.b64decode(item.b64_json)
        images.append(
            GeneratedImage(
                data=data,
                media_type=image_media_type(data, declared),
                revised_prompt=item.revised_prompt or "",
            )
        )
    return Response(images=tuple(images), model=model, raw=final, stop_reason="completed")


def images_usage(final: ImagesResponse, *, per_image: bool) -> Usage | None:
    """The usage of an Images API answer, or ``None`` when the provider reported none.

    The text and image tokens of each side come apart when the provider details them (OpenAI,
    I01 check 1); undetailed output tokens of an image model are its image's. ``image_count``
    is there for a provider that bills per image (Meta, ``per_image``): for such a model the
    images drawn are the usage even when the answer has no ``usage``. On a model billed by tokens
    an answer without it reported nothing, never a known $0 (D67).
    """
    count = sum(1 for item in final.data or [] if item.b64_json)
    usage = final.usage
    if usage is None:
        return Usage(image_count=count) if per_image else None
    # Meta's answer leaves the details out (I01 check 7), although the SDK types them as required:
    # a model built from such a body has no such attribute.
    inputs = getattr(usage, "input_tokens_details", None)
    outputs = getattr(usage, "output_tokens_details", None)
    return Usage(
        input_tokens=inputs.text_tokens if inputs else usage.input_tokens,
        image_input_tokens=inputs.image_tokens if inputs else 0,
        output_tokens=outputs.text_tokens if outputs else 0,
        image_output_tokens=outputs.image_tokens if outputs else usage.output_tokens,
        image_count=count,
    )
