"""Reading a message's content: its texts, and what its images and documents hold.

Every adapter and the meter read content through here, so a part means the same to all of them.
"""

from __future__ import annotations

import base64
import binascii
import dataclasses
import json
from collections.abc import Mapping
from typing import Any
from urllib.parse import unquote_to_bytes

from ai_arch_toolkit.core._content import CachePart, DocumentPart, ImagePart
from ai_arch_toolkit.core._exceptions import RequestError

type MediaPart = ImagePart | DocumentPart


def content_parts(content: Any) -> str | list[Any]:
    """A message's content as plain text, or as the list of its parts."""
    if content is None:
        return ""
    if isinstance(content, list | tuple):
        return list(content)
    if isinstance(content, ImagePart | DocumentPart | CachePart | Mapping):
        return [content]
    return str(content)


def part_text(part: Any) -> str:
    """The text of a part that is neither an image nor a document.

    Raises:
        RequestError: The part is nothing a message takes (another library's block, an object).
    """
    if isinstance(part, str):
        return part
    if isinstance(part, CachePart):
        return part.content
    if isinstance(part, Mapping) and isinstance(part.get("text"), str):
        return part["text"]
    if isinstance(part, int | float):
        return str(part)
    raise RequestError(
        f"a message takes text, image(), document() and cache() parts, not {_kind(part)}"
    )


def assistant_text(content: Any) -> str:
    """The text of an assistant turn, its text parts joined by a blank line.

    Raises:
        RequestError: The turn holds an image or a document, which only a user turn takes.
    """
    parts = content_parts(content)
    if isinstance(parts, str):
        return parts
    return "\n\n".join(text for part in parts if (text := part_text(part)))


def _kind(part: object) -> str:
    kind = part.get("type") if isinstance(part, Mapping) else None
    return f"a {kind!r} block" if kind else type(part).__name__


def result_parts(content: Any) -> str | list[Any]:
    """A tool result's content: its text, or its parts when it holds an image, a document or
    text blocks. Any other value is written as JSON, as a tool's own return value is."""
    if isinstance(content, str):
        return content
    if isinstance(content, ImagePart | DocumentPart | CachePart):
        return [content]
    if isinstance(content, list | tuple) and any(_is_part(item) for item in content):
        return [item if _is_part(item) else json_text(item) for item in content]
    return json_text(content)


def _is_part(item: object) -> bool:
    if isinstance(item, Mapping):
        return item.get("type") == "text" and isinstance(item.get("text"), str)
    return isinstance(item, ImagePart | DocumentPart | CachePart)


def result_text(content: Any, provider: str) -> str:
    """A tool result's content for a ``provider`` whose tool results are text.

    Raises:
        RequestError: The result holds an image or a document.
    """
    parts = result_parts(content)
    if isinstance(parts, str):
        return parts
    if any(isinstance(part, ImagePart | DocumentPart) for part in parts):
        raise RequestError(
            f"{provider} takes text only in a tool result: send its images and documents in a "
            "user message after it"
        )
    return "\n".join(part_text(part) for part in parts)


def json_text(value: Any) -> str:
    """``value`` as the text a model reads: a string as it is, anything else as JSON. Accents stay
    as written (``\\u00e7`` takes a model more tokens than ``ç``), and what JSON has no form for
    is written as text."""
    return (
        value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=_plain)
    )


def _plain(value: Any) -> Any:
    """What JSON has no form for, as something it has: a model's or a dataclass's fields, a set as
    a list, bytes as their number, anything else (a date, a path, a decimal) as its text."""
    if callable(dump := getattr(value, "model_dump", None)) and not isinstance(value, type):
        return dump(mode="json")
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {item.name: getattr(value, item.name) for item in dataclasses.fields(value)}
    if isinstance(value, set | frozenset):
        return list(value)
    if isinstance(value, bytes | bytearray):
        return f"<{len(value)} bytes>"
    return dict(value) if isinstance(value, Mapping) else str(value)


# ---------------------------------------------------------------------------
# Images and documents
# ---------------------------------------------------------------------------


def web_url(part: MediaPart) -> str | None:
    """The web address of a part given by one, which the provider fetches itself."""
    source = part.source
    if isinstance(source, str) and source.startswith(("https://", "http://")):
        return source
    return None


def media_bytes(part: MediaPart) -> bytes:
    """The bytes of a part given as bytes, base64 text or a ``data:`` URL.

    Raises:
        RequestError: The part is a web address, or its text is not base64.
    """
    source = part.source
    if isinstance(source, bytes):
        return source
    if web_url(part) is not None:
        raise RequestError("this provider takes the file itself: pass its bytes, not a web URL")
    encoded = _encoded(source)
    if encoded is None:
        return unquote_to_bytes(source.partition(",")[2])
    try:
        return base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise RequestError(
            "an image or document given as text must be base64, a data: URL or a web URL"
        ) from exc


def _encoded(source: str) -> str | None:
    """The base64 text of a source, or ``None`` for a ``data:`` URL written another way."""
    if source.startswith("data:"):
        head, comma, data = source.partition(",")
        if comma and not head.endswith(";base64"):
            return None
        source = data if comma else source
    return "".join(source.split())


def media_base64(part: MediaPart) -> str:
    """The part's bytes as base64 text (raises as :func:`media_bytes` does)."""
    data = media_bytes(part)
    encoded = _encoded(part.source) if isinstance(part.source, str) else None
    return base64.b64encode(data).decode("ascii") if encoded is None else encoded


def data_url(part: MediaPart) -> str:
    """The part's bytes as a ``data:`` URL."""
    return f"data:{media_type(part)};base64,{media_base64(part)}"


def media_type(part: MediaPart) -> str:
    """The MIME type of a part's bytes: an image's by its signature (providers refuse one that
    does not match), then the one its ``data:`` URL names, else the part's own."""
    declared = part.media_type
    source = part.source
    if isinstance(source, str) and source.startswith("data:"):
        declared = source[5:].partition(",")[0].partition(";")[0] or declared
    if isinstance(part, ImagePart) and web_url(part) is None:
        return image_media_type(media_bytes(part), declared)
    return declared


_SIGNATURES = (
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    (b"\xff\xd8\xff", "image/jpeg"),
    (b"GIF8", "image/gif"),
)


def image_media_type(data: bytes, declared: str | None = None) -> str:
    """The MIME type of image bytes by their signature, else the ``declared`` one."""
    for signature, found in _SIGNATURES:
        if data.startswith(signature):
            return found
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return declared or "application/octet-stream"


# ---------------------------------------------------------------------------
# Broken characters
# ---------------------------------------------------------------------------


def whole_text[T](value: T) -> T:
    """``value`` with each half of a broken character in its strings replaced by ``\\ufffd``.

    Half an emoji (a lone surrogate, which JSON text such as ``"\\ud83d"`` decodes to) cannot be
    encoded: one in a tool result would fail every later request of its conversation. What holds
    none comes back as it was; images, documents and provider objects are not looked into.
    """
    return _whole(value)


def _whole(value: Any) -> Any:
    if isinstance(value, str):
        return _whole_string(value)
    if isinstance(value, CachePart):
        content = _whole_string(value.content)
        return value if content is value.content else CachePart(content, value.ttl)
    if isinstance(value, dict):
        kept = {_whole(key): _whole(item) for key, item in value.items()}
        same = all(kept.get(key) is item for key, item in value.items())
        return value if same else kept
    if isinstance(value, list | tuple):
        items = [_whole(item) for item in value]
        same = all(new is old for new, old in zip(items, value, strict=True))
        return value if same else type(value)(items) if type(value) in (list, tuple) else items
    return value


def _whole_string(text: str) -> str:
    if text.isascii():
        return text
    try:
        text.encode()
    except UnicodeEncodeError:  # two halves that belong together become their character
        return text.encode("utf-16", "surrogatepass").decode("utf-16", "replace")
    return text
