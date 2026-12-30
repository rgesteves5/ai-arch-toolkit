"""Central redaction utilities for traces, logs, and runtime payloads."""

from __future__ import annotations

import re
import traceback
from dataclasses import asdict, dataclass, is_dataclass
from enum import StrEnum
from typing import Any, Literal

from ai_arch_toolkit.core._response import UnreadInput

type TraceMode = Literal["metadata_only", "redacted", "full_debug"]

REDACTED = "[REDACTED]"


class RedactionMode(StrEnum):
    """Supported trace serialization modes."""

    METADATA_ONLY = "metadata_only"
    REDACTED = "redacted"
    FULL_DEBUG = "full_debug"


@dataclass(frozen=True, slots=True)
class RedactionPolicy:
    """Configuration for recursive payload redaction."""

    trace_mode: TraceMode = "redacted"
    replacement: str = REDACTED


class Redactor:
    """Redact sensitive values from nested runtime payloads."""

    def __init__(self, policy: RedactionPolicy | None = None) -> None:
        self.policy = policy or RedactionPolicy()

    def redact(self, value: Any) -> Any:
        """Return a redacted copy of ``value``."""
        if self.policy.trace_mode == "full_debug":
            return value
        return self._redact_value(value)

    def redact_text(self, text: str) -> str:
        """Redact secrets from a text value."""
        if self.policy.trace_mode == "full_debug":
            return text
        return _redact_text(text, self.policy.replacement)

    def _redact_value(self, value: Any) -> Any:
        if value is None or isinstance(value, bool | int | float):
            return value
        if isinstance(value, str):
            return self.redact_text(value)
        if isinstance(value, bytes):
            return self.policy.replacement
        if isinstance(value, tuple):
            return tuple(self._redact_value(item) for item in value)
        if isinstance(value, list):
            return [self._redact_value(item) for item in value]
        if isinstance(value, dict):
            return self._redact_dict(value)
        if is_dataclass(value) and not isinstance(value, type):
            return self._redact_value(asdict(value))
        return self.redact_text(repr(value))

    def _redact_dict(self, value: dict[Any, Any]) -> dict[Any, Any]:
        """A secret goes by its key; text that has no keys to go by goes whole."""
        unread = _unread_keys(value)
        return {
            key: self.policy.replacement
            if key in unread or _is_sensitive(key, item)
            else self._redact_value(item)
            for key, item in value.items()
        }


def _unread_keys(value: dict[Any, Any]) -> frozenset[Any]:
    """The keys of ``value`` whose text nobody could read: all of an input that could not be read,
    and of an answer or a message with such a call, the provider's own form of it."""
    if isinstance(value, UnreadInput):
        return frozenset(value)
    calls = value.get("tool_calls")
    if isinstance(calls, list | tuple) and any(
        isinstance(call, dict) and isinstance(call.get("input"), UnreadInput) for call in calls
    ):
        return frozenset(key for key in ("raw", "_raw") if value.get(key) is not None)
    return frozenset()


def redact_text(text: str, policy: RedactionPolicy | None = None) -> str:
    """Redact secrets from text with the default redaction policy."""
    return Redactor(policy).redact_text(text)


def redacted_traceback(exc: BaseException, redactor: Redactor | None = None) -> str:
    """``exc`` and where it was raised, as Python prints them, with the secrets redacted: what a
    log takes of an exception that may quote a tool call's arguments, in place of ``exc_info``."""
    text = "".join(traceback.format_exception(exc)).rstrip()
    return (redactor or Redactor()).redact_text(text)


def redact(value: Any, policy: RedactionPolicy | None = None) -> Any:
    """Redact secrets from a nested value with the default redaction policy."""
    return Redactor(policy).redact(value)


# A key that contains one of these holds a secret, whatever its value.
_SENSITIVE = (
    "access_key",
    "api_key",
    "apikey",
    "authorization",
    "bearer",
    "connection_string",
    "database_url",
    "passphrase",
    "passwd",
    "password",
    "private_key",
    "secret",
)
_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")


def _is_sensitive(key: Any, value: Any) -> bool:
    """Whether a mapping's ``value`` is a secret by its ``key``: ``apiKey``, ``X-Api-Key``,
    ``db_password``, ``authtoken``. A count of tokens (``input_tokens: 12``,
    ``tokens: {"input": 5}``) is none."""
    if not isinstance(key, str):
        return False
    name = _CAMEL.sub("_", key).lower().replace("-", "_").replace(" ", "_")
    name = _HARMLESS.sub("", name)
    if any(fragment in name for fragment in _SENSITIVE):
        return True
    words = name.split("_")
    if "pwd" in words or name.endswith(_SECRET_ENDS):
        return True
    if "token" not in name:
        return False
    counts = "tokens" in name or not _COUNT_WORDS.isdisjoint(words)
    return not (counts and _only_numbers(value))


# What a name ends with when it holds a secret: "credential_type" and "cookie_consent" hold none.
_SECRET_ENDS = ("cookie", "cookies", "credential", "credentials", "token")
_COUNT_WORDS = frozenset(
    {"budget", "cost", "count", "limit", "price", "rate", "size", "usage", "window"}
)
# A tokenizer, and a secretary: "secretaria" is an office in Portuguese.
_HARMLESS = re.compile(r"tokeni[sz][a-z]*|secret(?:ary|[a\u00e1]ri)[^\W_]*")


def _only_numbers(value: Any) -> bool:
    if isinstance(value, dict):
        value = value.values()
    elif not isinstance(value, list | tuple):
        return value is None or isinstance(value, bool | int | float)
    return all(_only_numbers(item) for item in value)


_NAMES = (
    r"api[_-]?key|access[_-]?key|private[_-]?key|(?<!max[_-])token|secret|password|passwd|passphrase|pwd"
    r"|credentials?"
)
# A value ends at a backslash only before a quote, which closes JSON inside a string.
_VALUE = r"(?:[^\s,'\"\\}]|\\(?![\"']))+"
_SCHEMES = (
    r"aws4-hmac-sha256|api-?key|basic|bearer|digest|hawk|key|negotiate|ntlm|oauth|token"
    r"|[a-z]+-token"
)
# An ``Authorization`` header, at the start of a word or after a line break written as ``\n``: JSON
# holds a request that way. A credential stops at such a line break.
_HEADER = r"(?:\b|(?<=\\[nrt]))authorization\\?[\"']?\s*{sign}\s*\\?[\"']?"
_AUTHORIZATION, _AUTHORIZATION_LINE = _HEADER.format(sign="[:=]"), _HEADER.format(sign=":")
_LETTER = r"(?:[^\s,'\"\\}]|\\(?![\"'nrt\\]))"
# What is no word of prose: it is long, or it has a digit.
_CREDENTIAL = rf"(?={_LETTER}{{16}}|(?:(?![0-9]){_LETTER})*[0-9]){_LETTER}+"
# username="Ana", response="66f...": what some schemes send, at any depth of JSON.
_QUOTED = r"\\{0,8}\"(?:\\{0,8}|(?=[^\s,\"'}\])])[^\"\n]*)\""
_PART = rf"(?:[\w-]+\*=[^\s,\"\\]+|[\w-]+[ \t]*=[ \t]*(?:{_QUOTED}|[^\s,\"'\\]+))"
_COMMA = r"[ \t]*,[ \t]*"
_KEYS = "|".join(
    (
        r"sk-[A-Za-z0-9_-]{10,}",  # OpenAI, Anthropic, DeepSeek
        r"xai-[A-Za-z0-9]{20,}(?![A-Za-z0-9])",
        r"gsk_[A-Za-z0-9]{20,}(?![A-Za-z0-9])",  # Groq
        # Google: 35 more characters. It may end in "-", where \b never holds.
        r"AIza[0-9A-Za-z_-]{35}(?![0-9A-Za-z_-])",
        r"gh[pousr]_[A-Za-z0-9]{20,}",  # GitHub
        r"github_pat_[A-Za-z0-9_]{20,}",
        r"glpat-[A-Za-z0-9_-]{20,}",  # GitLab
        r"hf_[A-Za-z0-9]{20,}",  # Hugging Face
        r"npm_[A-Za-z0-9]{30,}",
        r"[rs]k_(?:live|test)_[A-Za-z0-9]{10,}",  # Stripe
        r"(?:AKIA|ASIA)[0-9A-Z]{16}(?![0-9A-Za-z])",  # AWS
        r"xox[a-z]-[A-Za-z0-9-]{10,}",  # Slack
        r"xapp-[A-Za-z0-9-]{10,}",
    )
)
# A JWT starts where a word does, a dash included: else each dash of a long run starts one again.
_JWT = r"(?<![A-Za-z0-9_-])eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}(?:\.[A-Za-z0-9_-]*)?"
# NAME = 100 in an environment file that only counts tokens: MAX_TOKENS, TOKEN_LIMIT.
_COUNT = (
    r"[A-Z0-9_]*(?:TOKENS(?:_PER_[A-Z]{1,10})?|TOKEN_(?:BUDGET|COUNT|LIMIT|SIZE|USAGE|WINDOW))"
    r"[ \t]*=[ \t]*[0-9]+[ \t]*$"
)

# Each pattern, and what stays of its match: the groups before the secret.
_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*?"
            r"(?:-----END [A-Z0-9 ]*PRIVATE KEY-----|\Z)",  # one cut short, to the end
            re.DOTALL,
        ),
        "",
    ),
    # Authorization: Digest username="Ana", response="66f...": every part, with the scheme kept.
    (
        re.compile(rf"(?i)({_AUTHORIZATION}(?:{_SCHEMES})[ \t]+){_PART}(?:{_COMMA}{_PART})*"),
        r"\1",
    ),
    # The same of a scheme that is not in the list. One part alone, without quotes, may be a log's.
    (
        re.compile(
            rf"(?i)({_AUTHORIZATION_LINE}[a-z][\w-]*[ \t]+)"
            rf"(?:{_PART}(?:{_COMMA}{_PART})+|[\w-]+[ \t]*=[ \t]*{_QUOTED})"
        ),
        r"\1",
    ),
    # Authorization: Basic dXNlcjpwYXNz. Without a scheme of the list, only what looks like a
    # credential: "Authorization: required" is prose. A scheme that looks like one goes with it.
    (
        re.compile(
            rf"(?i)({_AUTHORIZATION})(?:((?:(?:{_SCHEMES})[ \t]+)+){_LETTER}+"
            rf"|{_CREDENTIAL}(?:[ \t]+{_CREDENTIAL})?)"
        ),
        r"\1\2",
    ),
    (re.compile(rf"(?i)({_AUTHORIZATION_LINE}[a-z][\w-]*[ \t]+){_CREDENTIAL}"), r"\1"),
    (re.compile(r"\b(Bearer\s+)[A-Za-z0-9._~+/=-]+"), r"\1"),
    # In lower case "bearer" is also a word: what follows is a token when it has a digit.
    (re.compile(r"(?i)\b(bearer\s+)(?=[a-z._~+/=-]*[0-9])[a-z0-9._~+/=-]{8,}"), r"\1"),
    (re.compile(rf"(?<![A-Za-z0-9_])(?:{_KEYS})"), ""),
    (re.compile(_JWT), ""),
    (
        re.compile(
            r"\b(?:postgres(?:ql)?|mysql|mariadb|mongodb|rediss?|amqps?)(?:\+[a-z0-9]+)?"
            r"://[^\s'\"<>]+"
        ),
        "",
    ),
    # https://user:password@host
    (re.compile(r"(?i)\b([a-z][a-z0-9+.-]{0,20}://)[^\s/:@'\"<>]*:[^\s/'\"<>]+(?=@)"), r"\1"),
    (re.compile(r"(?im)^((?:[<>] ?)?(?:set-)?cookie:[ \t]*)[^\n]+"), r"\1"),
    # The same inside quotes, or after a line break written as \n: to the next one, or to the quote
    # that closes the text.
    (
        re.compile(
            r"(?i)(?:(?<=\\[nr])|(?<=[\"']))((?:set-)?cookie:[ \t]*)"
            r"(?:(?!\\{1,8}[nr]|\\{0,8}[\"'](?:[\s,}\])]|\Z))[^\n])+"
        ),
        r"\1",
    ),
    # export OPENAI_API_KEY=..., to the end of the line; MAX_TOKENS=100 is no secret.
    (
        re.compile(
            rf"(?im)^([ \t]*(?:export[ \t]+|set[ \t]+)?(?!{_COUNT})(?=[A-Z0-9_]+[ \t]*=)[A-Z0-9_]*"
            r"(?:API_?KEY|ACCESS_KEY|PRIVATE_KEY|TOKEN|SECRET|PASSWORD|PASSWD|PASSPHRASE"
            r"|CREDENTIAL)[A-Z0-9_]*[ \t]*=[ \t]*)([^\n#]+)"
        ),
        r"\1",
    ),
    # "password": "with spaces", in JSON or JSON inside a string, or in JSON cut inside the value
    (
        re.compile(
            rf"(?i)((?:{_NAMES})\\?[\"']?\s*[:=]\s*(\\?[\"']))"
            r"(?:(?!\2)[^\n])+(?=\2|\Z)"
        ),
        r"\1",
    ),
    (
        re.compile(rf"(?i)((?:{_NAMES})\\?[\"']?\s*[:=]\s*\\?[\"']?){_VALUE}"),
        r"\1",
    ),
)


# "name": " in JSON, at any depth of JSON inside a string: each depth adds backslashes to its
# quotes, and a value ends at the quote it opened with.
_NAMED = re.compile(r"(?<!\\)(\\*[\"'])(?P<name>[\w .-]{1,64})\1\s*:\s*(?P<quote>\\*[\"'])")
_SCHEME = re.compile(rf"(?i)(?:{_SCHEMES})[ \t]+(?=\S)")


def _redact_named(text: str, replacement: str) -> str:
    """Hide what a quoted name holds when the name is a secret as a key. One that was cut before
    its last quote goes to the end of its line. ``Authorization`` keeps its scheme."""
    written: list[str] = []
    end = 0
    for named in _NAMED.finditer(text):
        name, start = named["name"], named.end()
        if start < end or not _is_sensitive(name, ""):
            continue
        closing = re.compile(rf"(?<!\\){re.escape(named['quote'])}|\n|\Z").search(text, start)
        last = closing.start() if closing else len(text)
        if "authorization" in name.lower() and (scheme := _SCHEME.match(text, start, last)):
            start = scheme.end()
        value = text[start:last]
        if value and _is_sensitive(name, 0 if value.isdecimal() else value):
            written += (text[end:start], replacement)
            end = last
    return "".join((*written, text[end:]))


def _redact_text(text: str, replacement: str) -> str:
    text = _redact_named(text, replacement)
    for pattern, kept in _PATTERNS:
        text = pattern.sub(lambda match, kept=kept: match.expand(kept) + replacement, text)
    return text
