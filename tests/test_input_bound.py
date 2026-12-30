"""The input a strict budget holds is at least what the request takes (RD01, RD02)."""

from __future__ import annotations

import base64
import json
import time
import uuid
import zlib

import pytest

from ai_arch_toolkit.core import (
    AdmissionDenied,
    MeterScope,
    ModelPricing,
    OperationRequest,
    Response,
    RunConfig,
    ToolCall,
    Usage,
    cache,
    document,
    image,
    user,
)
from ai_arch_toolkit.core._content import CachePart
from ai_arch_toolkit.core._input_bound import UNREAD_MEDIA_TOKENS, media_tokens, text_tokens
from ai_arch_toolkit.core._metering._worst_case import worst_case
from ai_arch_toolkit.core._pricing import PricingRegistry
from ai_arch_toolkit.core._response import UnreadInput
from ai_arch_toolkit.toolkit.budget import BudgetController, BudgetPolicy, SharedBudget
from tests.fake_provider import MODEL, fake_llm

# Each text with the tokens it takes, the most of cl100k_base and o200k_base (tiktoken 0.14).
TEXTS = {
    "prose": (
        "A strict budget holds the worst case of a call before it is sent, so calls in parallel "
        "cannot pass the cap. " * 10,
        241,
    ),
    "numbers": (
        json.dumps(
            [{"id": i, "v": i * 7.25, "day": f"2026-12-{i % 28 + 1:02d}"} for i in range(60)]
        ),
        1502,
    ),
    "ids": (
        " ".join(str(uuid.UUID(int=i * 0x1234567890ABCDEF1234567)) for i in range(1, 30)),
        634,
    ),
    "base64": (base64.b64encode(bytes(i * 37 % 256 for i in range(900))).decode(), 871),
    "chinese": ("今天的天气非常好我们一起去公园散步然后在湖边吃午饭。" * 10, 330),
    "hindi": ("आज मौसम बहुत अच्छा है और हम पार्क जाएंगे। " * 10, 441),
    "russian": ("Сегодня хорошая погода, и мы пойдём гулять в парк. " * 10, 281),
}


@pytest.mark.parametrize("name", TEXTS)
def test_no_text_takes_more_tokens_than_are_held(name: str) -> None:
    text, tokens = TEXTS[name]
    assert tokens <= text_tokens(text) <= 2 * tokens


def test_a_text_of_lone_surrogates_is_measured_too() -> None:
    assert text_tokens("\ud800" * 10) > 0


# ── pictures ─────────────────────────────────────────────────────────────────


def _png(width: int, height: int) -> bytes:
    return b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR" + width.to_bytes(4) + height.to_bytes(4)


def _jpeg(width: int, height: int) -> bytes:
    exif = b"\xff\xe1" + (70_002 % 65_536).to_bytes(2) + bytes(70_000 % 65_536)
    frame = b"\xff\xc0\x00\x11\x08" + height.to_bytes(2) + width.to_bytes(2) + bytes(10)
    return b"\xff\xd8" + exif + frame


def _gif(width: int, height: int) -> bytes:
    return b"GIF89a" + width.to_bytes(2, "little") + height.to_bytes(2, "little")


def _webp(width: int, height: int) -> bytes:
    size = (width - 1).to_bytes(3, "little") + (height - 1).to_bytes(3, "little")
    return b"RIFF\x00\x00\x00\x00WEBPVP8X\x0a\x00\x00\x00\x00\x00\x00\x00" + size


@pytest.mark.parametrize("made", [_png, _jpeg, _gif, _webp])
def test_a_picture_is_held_by_its_size(made: object) -> None:
    data = made(1024, 1000)  # type: ignore[operator]
    assert media_tokens(image(data)) == 2560  # 32 x 32 patches, 2.5 tokens each
    assert media_tokens(image(base64.b64encode(data).decode())) == 2560
    assert media_tokens(image("data:image/png;base64," + base64.b64encode(data).decode())) == 2560


def test_a_picture_holds_between_the_least_and_the_most_a_provider_counts() -> None:
    assert media_tokens(image(_png(10, 10))) == 1_200
    assert media_tokens(image(_png(9000, 9000))) == 12_000


@pytest.mark.parametrize(
    "part",
    [
        image("https://example.com/a.png"),
        image(b"not a picture"),
        image("not base64 either!"),
        document("https://example.com/a.pdf"),
        {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
    ],
)
def test_what_cannot_be_read_holds_an_allowance(part: object) -> None:
    assert media_tokens(part) == UNREAD_MEDIA_TOKENS


# ── documents ────────────────────────────────────────────────────────────────


def test_a_pdf_is_held_by_its_pages() -> None:
    pages = b"<< /Type /Pages /Count 40 >>" + b"<< /Type /Page /Parent 1 0 R >>" * 40
    assert media_tokens(document(b"%PDF-1.4\n" + pages)) == 40 * 6_000


def test_the_pages_of_a_compressed_pdf_are_counted() -> None:
    objects = zlib.compress(b"<</Type/Page/Parent 1 0 R>>" * 25)
    stream = b"<</Type/ObjStm/N 25/Filter/FlateDecode>>stream\r\n" + objects + b"\nendstream"
    broken = b"<</Type/ObjStm>>stream\nnot zlib\nendstream"
    assert media_tokens(document(b"%PDF-1.7\n" + broken + stream)) == 25 * 6_000


def test_a_large_pdf_is_measured_in_time_proportional_to_its_size() -> None:
    """Each stream copied the rest of the file: 4 s for 6,000 of them in 30 MB."""
    objects = zlib.compress(b"<</Type/Page/Parent 1 0 R>>")
    stream = b"<</Type/ObjStm>>stream\n" + objects + b"\nendstream" + b"\x01" * 5_000
    data = b"%PDF-1.7\n" + stream * 6_000

    started = time.perf_counter()
    tokens = media_tokens(document(data))

    assert tokens == 6_000 * 6_000
    assert time.perf_counter() - started < 1.0


def test_a_document_that_cannot_be_read_is_held_by_its_length() -> None:
    assert media_tokens(document(b"%PDF-1.7\n" + b"\x00" * 3_000_000)) == 1_500_004


def test_a_text_document_is_held_as_text() -> None:
    assert media_tokens(document(b"a,b\n1,2\n", media_type="text/csv")) == text_tokens(
        "a,b\n1,2\n"
    )


# ── the hold ─────────────────────────────────────────────────────────────────

OK = Response(text="ok", usage=Usage(input_tokens=1, output_tokens=1), model=MODEL)
NUMBERS = json.dumps([{"id": i, "v": i * 7.25} for i in range(3000)])
PDF = document(b"%PDF-1.4\n" + b"<< /Type /Page >>" * 100)


@pytest.mark.parametrize("content", [NUMBERS, [PDF, "Summarise it."]])
async def test_an_input_dearer_than_the_cap_is_not_sent(content: object) -> None:
    # $3 per million input tokens: about 60,000 tokens of numbers, 600,000 of pages.
    llm, provider = fake_llm(OK, max_tokens=10)
    budget = BudgetController(BudgetPolicy(max_cost=0.10, reserve="strict"))
    with MeterScope(RunConfig(controller=budget)), pytest.raises(AdmissionDenied):
        await llm.complete([user(content)])  # type: ignore[arg-type]
    with (
        MeterScope(RunConfig(shared=SharedBudget(BudgetPolicy(max_cost=0.10)))),
        pytest.raises(AdmissionDenied),
    ):
        await llm.complete([user(content)])  # type: ignore[arg-type]
    assert provider.calls == 0


async def test_a_turn_replayed_from_the_sdks_object_is_not_measured_as_text() -> None:
    # Its signature is opaque: 400,000 characters of it hold 100,000 tokens, not 400,000.
    signature = "Q" * 400_000
    llm, provider = fake_llm(OK, max_tokens=10)
    turn = {"role": "assistant", "content": "hi", "_raw": signature}
    budget = BudgetController(BudgetPolicy(max_cost=0.50, reserve="strict"))
    with MeterScope(RunConfig(controller=budget)):
        await llm.complete([user("a"), turn, user("b")])
    assert provider.calls == 1


async def test_the_text_of_an_input_that_could_not_be_read_is_held() -> None:
    """Its printed form hides the text (a trace), and the next request still sends all of it."""
    llm, provider = fake_llm("never sent", max_tokens=1)
    call = ToolCall(id="c", name="save", input=UnreadInput(_raw='{"digits": "' + "7 1 " * 10_000))
    turn = Response(text="", tool_calls=(call,)).to_message()
    policy = BudgetPolicy(max_input_tokens=15_000, reserve="strict")

    with (
        pytest.raises(AdmissionDenied),
        MeterScope(RunConfig(controller=BudgetController(policy))),
    ):
        await llm.complete([user("go"), turn])

    assert provider.calls == 0


def _facts(**facts: object) -> OperationRequest:
    return OperationRequest(
        kind="llm",
        parent_span_id="run",
        model="m",
        declared_max_output_tokens=0,
        input_token_bound=1_000_000,
        **facts,  # type: ignore[arg-type]
    )


def test_the_input_is_held_at_the_price_of_writing_it_to_a_cache() -> None:
    registry = PricingRegistry()
    registry.register("m", ModelPricing(input=2.0, output=10.0, cache_write=2.5, cache_read=0.2))
    held = worst_case(_facts(), registry)
    assert held is not None and held.cost.to_float() == pytest.approx(2.5)
    held = worst_case(_facts(long_cache_writes=True), registry)
    assert held is not None and held.cost.to_float() == pytest.approx(4.0)


async def test_a_one_hour_cache_part_is_held_at_its_price() -> None:
    text = "word " * 60_000  # 100,000 tokens at $3: $0.30, $0.375 written, $0.60 for an hour
    budget = BudgetController(BudgetPolicy(max_cost=0.45, reserve="strict"))
    llm, provider = fake_llm(OK, OK, max_tokens=10)
    with MeterScope(RunConfig(controller=budget)):
        await llm.complete([user([cache(text)])])
    with MeterScope(RunConfig(controller=budget)), pytest.raises(AdmissionDenied):
        await llm.complete([user([CachePart(text, ttl="1h")])])
    assert provider.calls == 1
