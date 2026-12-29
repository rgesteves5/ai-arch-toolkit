"""Explicit, pluggable template engines."""

from __future__ import annotations

import re
import string
from collections.abc import Mapping
from typing import Any, Protocol

from ai_arch_toolkit.core._extras import install_command
from ai_arch_toolkit.toolkit.prompts._errors import PromptTemplateError


class TemplateEngine(Protocol):
    """Render explicitly templated prompt content."""

    name: str

    def render(self, template: str, variables: Mapping[str, Any]) -> str:
        """Render one template string."""
        ...

    def variables(self, template: str) -> frozenset[str]:
        """Return statically discoverable variable names."""
        ...


class StringTemplateEngine:
    """Strict stdlib `${name}` template rendering without code execution."""

    name = "string-template"

    def render(self, template: str, variables: Mapping[str, Any]) -> str:
        normalized = {name: _stringify(value) for name, value in variables.items()}
        try:
            return string.Template(template).substitute(normalized)
        except KeyError as exc:
            raise PromptTemplateError(
                f"template requires missing variable {exc.args[0]!r}"
            ) from exc
        except ValueError as exc:
            raise PromptTemplateError(f"invalid string template: {exc}") from exc

    def variables(self, template: str) -> frozenset[str]:
        names: set[str] = set()
        for match in string.Template.pattern.finditer(template):
            if match.group("invalid") is not None:
                raise PromptTemplateError(f"invalid string template near offset {match.start()}")
            name = match.group("named") or match.group("braced")
            if name:
                names.add(name)
        return frozenset(names)


# What one operation of a Jinja template, and the whole text it renders, may reach.
_MOST_CHARS = 10_000_000
_MOST_BITS = 100_000
_FORMAT_WIDTH = re.compile(r"%[-+ #0]*([\d*]+(?:\.[\d*]+)?|\.[\d*]+)")


def _check_operation(operator: str, left: Any, right: Any) -> None:
    """Refuse the ``*``, ``**`` or ``%`` whose result would be past the bounds.

    Raises:
        ValueError: It would.
    """
    if operator == "%":
        for width in _FORMAT_WIDTH.findall(left) if isinstance(left, str) else ():
            if "*" in width or any(int(n) > _MOST_CHARS for n in re.findall(r"\d+", width)):
                raise ValueError(f"the format width {width!r} is not one a template may use")
    elif isinstance(left, int) and isinstance(right, int):
        bits = left.bit_length() * right if operator == "**" else left.bit_length()
        if bits > _MOST_BITS or right.bit_length() > _MOST_BITS:
            raise ValueError("the number is longer than a template may compute")
    elif operator == "*":
        text, times = (right, left) if isinstance(left, int) else (left, right)
        sized = isinstance(text, str | list | tuple) and isinstance(times, int)
        if sized and len(text) * times > _MOST_CHARS:
            raise ValueError("the repetition is longer than a template may render")


class JinjaTemplateEngine:
    """Optional sandboxed Jinja rendering with strict undefined variables.

    A template that repeats a text, raises a number or renders past fixed bounds is refused
    instead of taking the process's memory. What it computes without rendering has no such bound:
    a template is code, to be loaded from who is trusted with the process's time.
    """

    name = "jinja2"

    def _environment(self):
        try:
            from jinja2 import StrictUndefined
            from jinja2.sandbox import SandboxedEnvironment
        except ImportError:
            raise ImportError(
                f"jinja2 is required for Jinja prompt templates: {install_command('templates')}"
            ) from None

        class Bounded(SandboxedEnvironment):
            intercepted_binops = frozenset({"*", "**", "%"})

            def call_binop(self, context: Any, operator: str, left: Any, right: Any) -> Any:
                _check_operation(operator, left, right)
                return super().call_binop(context, operator, left, right)

        environment = Bounded(undefined=StrictUndefined, autoescape=False)
        center, form = environment.filters["center"], environment.filters["format"]

        def bounded_center(value: str, width: int = 80) -> str:
            _check_operation("*", " ", width)
            return center(value, width)

        def bounded_format(value: str, *args: Any, **kwargs: Any) -> str:
            _check_operation("%", str(value), None)
            return form(value, *args, **kwargs)

        environment.filters.update(center=bounded_center, format=bounded_format)
        return environment

    def render(self, template: str, variables: Mapping[str, Any]) -> str:
        environment = self._environment()
        try:
            parts: list[str] = []
            length = 0
            for part in environment.from_string(template).generate(dict(variables)):
                parts.append(part)
                length += len(part)
                if length > _MOST_CHARS:
                    raise ValueError(f"the text is longer than {_MOST_CHARS:,} characters")
            return "".join(parts)
        except Exception as exc:
            raise PromptTemplateError(f"Jinja template rendering failed: {exc}") from exc

    def variables(self, template: str) -> frozenset[str]:
        try:
            from jinja2 import meta
        except ImportError as exc:
            self._environment()
            raise AssertionError("unreachable") from exc
        environment = self._environment()
        try:
            parsed = environment.parse(template)
        except Exception as exc:
            raise PromptTemplateError(f"invalid Jinja template: {exc}") from exc
        return frozenset(meta.find_undeclared_variables(parsed))


def _stringify(value: Any) -> str:
    if isinstance(value, str):
        return value
    if value is True:
        return "true"
    if value is False:
        return "false"
    if value is None:
        return ""
    if isinstance(value, int | float):
        return str(value)
    import json

    return json.dumps(value, ensure_ascii=False)


def template_engine(
    engine: str | TemplateEngine,
) -> TemplateEngine:
    """Resolve a built-in template-engine name or return an engine object."""
    if not isinstance(engine, str):
        return engine
    normalized = engine.lower()
    if normalized in {"string", "string-template", "stdlib"}:
        return StringTemplateEngine()
    if normalized in {"jinja", "jinja2"}:
        return JinjaTemplateEngine()
    raise ValueError("unknown template engine; expected one of: jinja2, string-template")


__all__ = [
    "JinjaTemplateEngine",
    "StringTemplateEngine",
    "TemplateEngine",
    "template_engine",
]
