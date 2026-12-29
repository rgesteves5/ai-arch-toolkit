"""Tests for central redaction utilities."""

from __future__ import annotations

import json
import time
from typing import Any

import pytest

from ai_arch_toolkit.core._redaction import RedactionPolicy, Redactor, redact, redact_text


def test_redact_text_masks_common_secret_shapes() -> None:
    text = """
OPENAI_API_KEY=sk-testsecret1234567890
Authorization: Bearer abc.def.ghi
DATABASE_URL=postgresql://user:pass@example.com/db
-----BEGIN PRIVATE KEY-----
abc123
-----END PRIVATE KEY-----
"""

    redacted = redact_text(text)

    assert "sk-testsecret1234567890" not in redacted
    assert "abc.def.ghi" not in redacted
    assert "user:pass@example.com" not in redacted
    assert "BEGIN PRIVATE KEY" not in redacted
    assert "[REDACTED]" in redacted


def test_sensitive_dict_keys_are_replaced() -> None:
    redactor = Redactor()

    payload = redactor.redact(
        {
            "api_key": "sk-testsecret1234567890",
            "nested": {"password": "secret-password"},
            "safe": "visible",
        }
    )

    assert payload["api_key"] == "[REDACTED]"
    assert payload["nested"]["password"] == "[REDACTED]"
    assert payload["safe"] == "visible"


def test_full_debug_policy_returns_unredacted_text() -> None:
    redactor = Redactor(RedactionPolicy(trace_mode="full_debug"))

    text = "OPENAI_API_KEY=sk-testsecret1234567890"

    assert redactor.redact_text(text) == text


def test_provider_keys_are_masked_by_their_prefix() -> None:
    xai = "xai-" + "A1b2C3d4" * 10
    groq = "gsk_" + "Zz9Yy8Xx" * 6 + "Ww7v"
    google = "AIza" + "SyD-x_9" * 5  # 39 characters; may hold "-" and "_"
    google_dash_end = "AIza" + "B" * 34 + "-"
    text = f"xai {xai}, groq {groq}, google {google} and {google_dash_end}."

    redacted = redact_text(text)

    for key in (xai, groq, google, google_dash_end):
        assert key not in redacted
    assert redacted == "xai [REDACTED], groq [REDACTED], google [REDACTED] and [REDACTED]."


def test_words_that_only_look_like_key_prefixes_stay() -> None:
    text = "taxai-like words, gsk_short, AIzaTooShort and a maxai-1234567890abcdefghij word"
    assert redact_text(text) == text


GITHUB = "ghp_" + "a1B2" * 9
JWT = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0In0.abc-def_g"


@pytest.mark.parametrize(
    ("text", "redacted"),
    [
        (f"clone with {GITHUB}.", "clone with [REDACTED]."),
        ("github_pat_" + "a1B2_" * 8, "[REDACTED]"),
        ("key AKIAIOSFODNN7EXAMPLE used", "key [REDACTED] used"),
        ("xoxb-123456789012-abcdef", "[REDACTED]"),
        (f"jwt {JWT}", "jwt [REDACTED]"),
        ("Authorization: Basic dXNlcjpwYXNz", "Authorization: Basic [REDACTED]"),
        ('{"Authorization": "Bearer abc"}', '{"Authorization": "Bearer [REDACTED]"}'),
        ("bearer abc123def456", "bearer [REDACTED]"),
        ("https://ana:s3nha@host/a?b=1", "https://[REDACTED]@host/a?b=1"),
        ("mongodb+srv://u:p@h/db", "[REDACTED]"),
        ("rediss://u:p@h", "[REDACTED]"),
        ("postgresql+asyncpg://u:p@h/db", "[REDACTED]"),
        ("export OPENAI_API_KEY=abc def", "export OPENAI_API_KEY=[REDACTED]"),
        ("access_token: abc", "access_token: [REDACTED]"),
        ("accessToken=abc", "accessToken=[REDACTED]"),
        ("passwd=abc", "passwd=[REDACTED]"),
        ('{"password": "hun ter2", "a": 1}', '{"password": "[REDACTED]", "a": 1}'),
        (r"{\"password\": \"hun ter2\"}", r"{\"password\": \"[REDACTED]\"}"),
        ("Set-Cookie: id=1; Path=/", "Set-Cookie: [REDACTED]"),
        ("-----BEGIN RSA PRIVATE KEY-----\nabc", "[REDACTED]"),  # cut short
        (r"net use /user:x password=P@ss\w0rd!", "net use /user:x password=[REDACTED]"),
        (r"password: ab\cd1234 now", "password: [REDACTED] now"),
        ("SECRET_PIN=123456", "SECRET_PIN=[REDACTED]"),
        ("export TOKEN_2=998877", "export TOKEN_2=[REDACTED]"),
        ("prod-sk-ant-" + "a1" * 8, "prod-[REDACTED]"),
        ("Authorization: a1b2c3d4", "Authorization: [REDACTED]"),
        ("authtoken=abc", "authtoken=[REDACTED]"),
    ],
)
def test_a_secret_is_masked_and_what_names_it_stays(text: str, redacted: str) -> None:
    assert redact_text(text) == redacted


@pytest.mark.parametrize(
    "text",
    [
        "input_tokens: 12, max_tokens = 100",
        "max_token: 100",
        "MAX_TOKENS=4096",
        "the bearer of good news",
        "Basic information about this",
        "https://example.com:8080/a@b",
        "write to ana@example.com",
        "task-1234567890123 and risk-assessment-of-things",
        "the token bucket: empty",
        "Authorization: required for this endpoint",
        "TOKEN_LIMIT=100",
        "TOKENS_PER_MINUTE=100",
    ],
)
def test_what_is_no_secret_stays(text: str) -> None:
    assert redact_text(text) == text


@pytest.mark.parametrize(
    ("payload", "redacted"),
    [
        ({"input_tokens": 3, "tokens": {"input": 2}}, {"input_tokens": 3, "tokens": {"input": 2}}),
        ({"token_limit": 5}, {"token_limit": 5}),
        ({"token": 12345}, {"token": "[REDACTED]"}),
        ({"authtoken": "a", "token1": "a"}, {"authtoken": "[R]", "token1": "[R]"}),
        ({"tokens": {"github": "a"}}, {"tokens": "[R]"}),
        ({"auth_tokens": [{"value": "a"}]}, {"auth_tokens": "[R]"}),
        (
            {"tokens_used": [1, 2], "token_count": None},
            {"tokens_used": [1, 2], "token_count": None},
        ),
        ({"tokenizer": "cl100k_base"}, {"tokenizer": "cl100k_base"}),
        ({"token_pin": 123456}, {"token_pin": "[R]"}),
        ({"credential_type": "x", "cookie_consent": True},) * 2,
        ({"accessToken": "a", "tokens": ["a"]}, dict.fromkeys(("accessToken", "tokens"), "[R]")),
        (
            {"passwd": 1, "pwd": "a", "credential": "a", "Cookie": "a", "cwd": "/a"},
            {**dict.fromkeys(("passwd", "pwd", "credential", "Cookie"), "[R]"), "cwd": "/a"},
        ),
    ],
)
def test_a_key_says_what_its_value_is(payload: Any, redacted: Any) -> None:
    """A count of tokens was masked in every trace, and ``accessToken`` was not."""
    shown = {k: "[REDACTED]" if v == "[R]" else v for k, v in redacted.items()}
    assert redact(payload) == shown


@pytest.mark.parametrize(
    "piece",
    [
        "TOKEN",
        "TOKENS_",
        "TOKENS_PER_",
        "A_TOKEN_",
        "a-",
        "a-sk-",
        "token",
        "password=\\",
        "password='",
        "eyJ-",
        "http://a:",
        "password=",
        "bearer ",
        "password" + " " * 50,
        "-----BEGIN PRIVATE KEY-----",
        "authorization: ",
        "\n",
    ],
)
def test_a_long_text_is_read_in_a_moment(piece: str) -> None:
    """The time grew with the square of a run of ``TOKEN``: 16,000 characters took 0.4 s."""
    started = time.perf_counter()
    redact_text(piece * (100_000 // len(piece)))
    assert time.perf_counter() - started < 2


@pytest.mark.parametrize(
    ("text", "masked"),
    [
        ('{"cookie": "a b", "city": "Lisbon"}', '{"cookie": "[REDACTED]", "city": "Lisbon"}'),
        ('"{\\"cookie\\": \\"a b\\"}"', '"{\\"cookie\\": \\"[REDACTED]\\"}"'),
        ("{'Set-Cookie': 'a=b; c=d'}", "{'Set-Cookie': '[REDACTED]'}"),
        ('{"cookie_consent": "yes"}', '{"cookie_consent": "yes"}'),
        ('{"cookie": ""}', '{"cookie": ""}'),
    ],
)
def test_a_quoted_name_in_a_text_goes_by_the_rule_of_a_key(text, masked):
    assert redact_text(text) == masked


def test_a_secret_in_the_kept_answer_of_a_provider_is_masked():
    from openai.types.responses import ResponseFunctionToolCall

    call = ResponseFunctionToolCall(
        arguments='{"cookie": "a b"}', call_id="c", name="f", type="function_call"
    )

    assert "a b" not in str(redact({"raw": call}))


@pytest.mark.parametrize(
    "text",
    [
        '{"cookie": "S1; csrftoken=S2; theme=S3"}',
        "{'Set-Cookie': 'sid=S1; access_token=S2; Path=/S3'}",
        '{"cookie": "sid=\\"S1\\"; t=\\"S2\\""}',
        '{"password": "a \\"S1\\" S2"}',
        '{"body": "{\\"cookie\\": \\"S1 x\\"}"}',
        '{"a": "{\\"b\\": \\"{\\\\\\"cookie\\\\\\": \\\\\\"S1 x\\\\\\"}\\"}"}',
        '{"cookie": "S1 S2',
        '{"path": "C:\\\\", "cookie": "S1 x"}',
    ],
)
@pytest.mark.parametrize("replacement", ["[REDACTED]", "", "x", "S"])
def test_no_part_of_a_named_secret_shows(text, replacement):
    said = redact_text(text, RedactionPolicy(replacement=replacement))
    assert not {"S1", "S2", "S3"} & {said[i : i + 2] for i in range(len(said))}


def test_a_count_and_a_secretary_stay_readable():
    text = '{"max_tokens": "500", "secretaria": "Sa\u00fade", "secretary": "Ana"}'
    assert redact_text(text) == text


@pytest.mark.parametrize(
    ("text", "masked"),
    [
        ("Authorization: Splunk 0123-abc", "Authorization: Splunk [REDACTED]"),
        ("Authorization: SharedKey acct:abc123==", "Authorization: SharedKey [REDACTED]"),
        ('Authorization: MAC id="h480", nonce="27:dj"', "Authorization: MAC [REDACTED]"),
        (
            'Authorization: Digest username="Ana", response="66f"',
            "Authorization: Digest [REDACTED]",
        ),
        (
            "Authorization: AWS4-HMAC-SHA256 Credential=AK/2015, Signature=5d67\nHost: a.b",
            "Authorization: AWS4-HMAC-SHA256 [REDACTED]\nHost: a.b",
        ),
        (
            "curl -H 'Authorization: Splunk 01-ab' a.b",
            "curl -H 'Authorization: Splunk [REDACTED]' a.b",
        ),
        (
            "curl -H 'Authorization: Basic dXNl=' a.b",
            "curl -H 'Authorization: Basic [REDACTED]' a.b",
        ),
        ("Authorization: GoogleLogin auth=DQ4x", "Authorization: GoogleLogin [REDACTED]"),
        ("Authorization: Bearer Bearer abc.d1", "Authorization: Bearer [REDACTED] [REDACTED]"),
        ("Authorization: HMAC-SHA256 s3cretVALUE", "Authorization: [REDACTED]"),
        ("Authorization: a1b2c3d4 expires soon", "Authorization: [REDACTED] expires soon"),
        (
            """{"cmd": "curl -H 'Authorization: OAuth oauth_token=ab' a.b", "exit_code": 7}""",
            """{"cmd": "curl -H 'Authorization: OAuth [REDACTED]' a.b", "exit_code": 7}""",
        ),
        (
            """curl -H "Authorization: Basic dXNl=" -H "X: y" a.b""",
            """curl -H "Authorization: Basic [REDACTED]" -H "X: y" a.b""",
        ),
    ],
)
def test_an_authorization_header_hides_its_credential_under_any_scheme(text, masked):
    assert redact_text(text) == masked


@pytest.mark.parametrize(
    "text",
    [
        "authorization: ask the admin of area 51",
        'authorization=ok status=500 path=/pay error="db down"',
        "authorization: denied user=ana policy=admin reason=expired",
    ],
)
def test_prose_and_a_log_line_about_authorization_stay(text):
    assert redact_text(text) == text


@pytest.mark.parametrize("written", [json.dumps, repr], ids=["json", "repr"])
@pytest.mark.parametrize("depth", [1, 2])
def test_the_headers_of_a_request_inside_a_text_are_hidden(written, depth):
    request = (
        "GET / HTTP/1.1\r\nAuthorization: Splunk 0123-S1\r\nCookie: sid=S2; t=S2 S2\r\n"
        'Proxy-Authorization: Digest username="S1", response="S2"\r\nHost: a.b\r\n\r\n'
    )
    text: object = {"request": request, "exit_code": 7}
    for _ in range(depth):
        text = written(text)
    said = redact_text(str(text))
    assert "S1" not in said
    assert "S2" not in said
    assert "Host: a.b" in said
    assert "exit_code" in said


def test_a_cookie_header_that_ends_a_quoted_text_is_hidden():
    assert redact_text('{"head": "Cookie: a=1; b=2", "code": 7}') == (
        '{"head": "Cookie: [REDACTED]", "code": 7}'
    )
    assert redact_text("'Cookie: a=1; b=2'") == "'Cookie: [REDACTED]'"
    assert redact_text("curl -H 'Cookie: a=1; b=2' a.b") == "curl -H 'Cookie: [REDACTED]' a.b"


@pytest.mark.parametrize(
    ("text", "redacted"),
    [
        ('{"password": "two words and', '{"password": "[REDACTED]'),
        ("{'secret': 'two words and", "{'secret': '[REDACTED]"),
        ('"{\\"password\\": \\"two words and', '"{\\"password\\": \\"[REDACTED]'),
        ('{"path": "/a", "note": "two wor', '{"path": "/a", "note": "two wor'),
    ],
)
def test_a_text_cut_inside_a_secret_hides_all_of_it(text: str, redacted: str) -> None:
    assert redact_text(text) == redacted
