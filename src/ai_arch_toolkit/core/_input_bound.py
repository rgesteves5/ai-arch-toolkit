"""The most input tokens a request's content can take, from the content alone (D49).

A strict budget and a shared ceiling hold it before the call, so these are bounds, not estimates:
each rule errs on the side of more tokens. No tokenizer is loaded; the text rule was checked
against ``cl100k_base`` and ``o200k_base`` on prose, code, numbers, identifiers and 8 scripts.
"""

from __future__ import annotations

import math
import re
import string
import zlib

from ai_arch_toolkit.core._content import DocumentPart, ImagePart
from ai_arch_toolkit.core._exceptions import RequestError
from ai_arch_toolkit.core._parts import media_bytes, media_type

_WORD_CHARS = (string.ascii_lowercase + " ").encode()
_WORD_CHARS_PER_TOKEN = 3  # prose takes 4 to 5; words no tokenizer knows, and other languages, 3
_HIGH = bytes(range(128, 256))
_REPLAYED_CHARS_PER_TOKEN = 4  # an SDK object's repr, mostly field names and signatures

# A picture costs its provider's tokens per 32x32 patch: 1.2 on gpt-5.5, 2.46 on the nano models
# (https://developers.openai.com/api/docs/guides/images-vision), 1.4 on Claude (a token per 750
# pixels, https://platform.claude.com/docs/en/build-with-claude/vision). gpt-5.5 takes the most,
# 10,000 patches; Gemini counts at least 1,120 tokens for any image.
_TOKENS_PER_PATCH = 2.5
_IMAGE_MIN, _IMAGE_MAX = 1_200, 12_000
UNREAD_MEDIA_TOKENS = _IMAGE_MAX
"""Held for an image or a document that cannot be read before the call: one given by its URL."""

# A PDF's page is its text (up to 3,000 tokens on a dense one) and its picture (1,568 on Claude,
# https://platform.claude.com/docs/en/build-with-claude/pdf-support; 3,000 on gpt-5.5).
_PAGE_TOKENS = 6_000
_PAGE = re.compile(rb"/Type\s*/Page(?![A-Za-z])")
_STREAM = re.compile(rb"stream\r?\n")
_OBJECTS_MAX = 16_000_000  # bytes inflated from one compressed object stream
_BYTES_PER_TOKEN = 2  # of a document that is neither text nor a PDF whose pages can be counted


def text_tokens(text: str) -> int:
    """The most tokens ``text`` takes.

    Lowercase letters and spaces make words, three to a token. Every other ASCII character (a
    digit, a capital, punctuation) may be a token of its own, and a character beyond ASCII as many
    as its UTF-8 bytes less one.
    """
    data = text.encode("utf-8", "replace")
    rest = data.translate(None, _WORD_CHARS)
    words = len(data) - len(rest)
    ascii_rest = len(rest.translate(None, _HIGH))
    beyond = len(text) - words - ascii_rest
    return math.ceil(words / _WORD_CHARS_PER_TOKEN) + len(rest) - beyond


def replayed_tokens(raw: object) -> int:
    """The tokens of a turn replayed from the SDK's object, beside its text: its thinking."""
    return math.ceil(len(str(raw)) / _REPLAYED_CHARS_PER_TOKEN)


def media_tokens(part: object) -> int:
    """The most tokens an image or a document takes."""
    if isinstance(part, ImagePart):
        size = _image_size(_bytes_of(part) or b"")
        return UNREAD_MEDIA_TOKENS if size is None else _image_tokens(*size)
    if isinstance(part, DocumentPart):
        data = _bytes_of(part)
        return UNREAD_MEDIA_TOKENS if data is None else _document_tokens(data, media_type(part))
    return UNREAD_MEDIA_TOKENS


def _bytes_of(part: ImagePart | DocumentPart) -> bytes | None:
    """What a part holds, or ``None`` when it is a web address or cannot be read."""
    try:
        return media_bytes(part)
    except RequestError:
        return None


def _image_tokens(width: int, height: int) -> int:
    patches = math.ceil(width / 32) * math.ceil(height / 32)
    return min(max(math.ceil(patches * _TOKENS_PER_PATCH), _IMAGE_MIN), _IMAGE_MAX)


def _image_size(data: bytes) -> tuple[int, int] | None:
    """An image's width and height, from its header: PNG, JPEG, GIF and WebP, the formats every
    provider takes."""
    if data.startswith(b"\x89PNG\r\n\x1a\n") and len(data) >= 24:
        return int.from_bytes(data[16:20]), int.from_bytes(data[20:24])
    if data.startswith((b"GIF87a", b"GIF89a")) and len(data) >= 10:
        return int.from_bytes(data[6:8], "little"), int.from_bytes(data[8:10], "little")
    if data.startswith(b"\xff\xd8"):
        return _jpeg_size(data)
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP" and len(data) >= 30:
        return _webp_size(data)
    return None


def _jpeg_size(data: bytes) -> tuple[int, int] | None:
    """The size in the frame header, after the segments before it."""
    at = 2
    while at + 9 <= len(data) and data[at] == 0xFF:
        marker = data[at + 1]
        if marker == 0xFF:  # padding
            at += 1
        elif 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
            return int.from_bytes(data[at + 7 : at + 9]), int.from_bytes(data[at + 5 : at + 7])
        else:
            at += 2 + int.from_bytes(data[at + 2 : at + 4])
    return None


def _webp_size(data: bytes) -> tuple[int, int] | None:
    kind = data[12:16]
    if kind == b"VP8X":
        return (
            int.from_bytes(data[24:27], "little") + 1,
            int.from_bytes(data[27:30], "little") + 1,
        )
    if kind == b"VP8L":
        bits = int.from_bytes(data[21:25], "little")
        return (bits & 0x3FFF) + 1, (bits >> 14 & 0x3FFF) + 1
    if kind == b"VP8 ":
        return (
            int.from_bytes(data[26:28], "little") & 0x3FFF,
            int.from_bytes(data[28:30], "little") & 0x3FFF,
        )
    return None


def _document_tokens(data: bytes, media_type: str) -> int:
    if media_type.startswith("text/"):
        return text_tokens(data.decode("utf-8", "replace"))
    if pages := _pdf_pages(data):
        return pages * _PAGE_TOKENS
    return max(len(data) // _BYTES_PER_TOKEN, UNREAD_MEDIA_TOKENS)


def _pdf_pages(data: bytes) -> int:
    """The page objects of a PDF, those in its compressed object streams included; ``0`` when
    none can be read (an encrypted file, or not a PDF)."""
    pages = len(_PAGE.findall(data))
    if b"/ObjStm" not in data:
        return pages
    for stream in _STREAM.finditer(data):
        if b"/ObjStm" not in data[max(stream.start() - 300, 0) : stream.start()]:
            continue
        end = data.find(b"endstream", stream.end())  # not a copy of the rest of the file
        packed = data[stream.end() : end if end >= 0 else None]
        try:
            objects = zlib.decompressobj().decompress(packed, _OBJECTS_MAX)
        except zlib.error:
            continue
        pages += len(_PAGE.findall(objects))
    return pages
