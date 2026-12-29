"""Pricing registry — estimates cost from token usage."""

from __future__ import annotations

import logging
import threading
import tomllib
from dataclasses import dataclass, fields
from datetime import UTC, date, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from ai_arch_toolkit.core._metering._cost import Cost
from ai_arch_toolkit.core._metering._money import Money
from ai_arch_toolkit.core._model_id import lookup

if TYPE_CHECKING:
    from ai_arch_toolkit.core._metering._operation import OperationRequest
    from ai_arch_toolkit.core._response import Usage

logger = logging.getLogger(__name__)

__all__ = ["ModelPricing", "PricingRegistry", "ToolPricing", "pricing"]

type PriceMatch = Literal["exact", "prefix"]


@dataclass(frozen=True, slots=True, kw_only=True)
class ModelPricing:
    """USD per 1M tokens; ``per_image`` and ``batch_per_image`` in USD per image.

    An image model's image tokens take ``image_input``/``image_output`` (each falls back to the
    text rate when left out); a provider that bills per image instead sets ``per_image``.

    A promotional price says the last day it applies (``until``, UTC) and the price from the day
    after (``then``); the registry picks the price of the day (D50).
    """

    input: float = 0.0
    output: float = 0.0
    cache_write: float | None = None
    cache_read: float | None = None
    batch_input: float | None = None
    batch_output: float | None = None
    batch_cache_write: float | None = None
    batch_cache_read: float | None = None
    # Long-context pricing (threshold boundary is provider-configurable)
    long_context_threshold: int | None = None
    long_context_inclusive: bool = False
    long_context_input: float | None = None
    long_context_output: float | None = None
    long_context_cache_write: float | None = None
    long_context_cache_read: float | None = None
    batch_long_context_input: float | None = None
    batch_long_context_output: float | None = None
    batch_long_context_cache_write: float | None = None
    batch_long_context_cache_read: float | None = None
    # Fast mode pricing
    fast_input: float | None = None
    fast_output: float | None = None
    fast_cache_write: float | None = None
    fast_cache_read: float | None = None
    fast_long_context_input: float | None = None
    fast_long_context_output: float | None = None
    fast_long_context_cache_write: float | None = None
    fast_long_context_cache_read: float | None = None
    # Image models
    image_input: float | None = None
    image_output: float | None = None
    batch_image_input: float | None = None
    batch_image_output: float | None = None
    per_image: float | None = None
    batch_per_image: float | None = None
    # A price with an end
    until: date | None = None
    then: ModelPricing | None = None

    def on(self, day: date) -> ModelPricing:
        """The price that applies on ``day``: this one until its ``until``, then the next."""
        price = self
        while price.until is not None and day > price.until and price.then is not None:
            price = price.then
        return price


_RATE_FIELDS = frozenset(field.name for field in fields(ModelPricing)) - {"until", "then"}
_PRICE_KEYS = _RATE_FIELDS | {"until", "then"}

# A cache kept for an hour is written at twice the input price of the mode the call is billed in:
# https://platform.claude.com/docs/en/about-claude/pricing#prompt-caching
_LONG_CACHE_WRITE = 2


def _refuse_unknown(name: str, values: dict[str, Any], known: frozenset[str]) -> None:
    """A misspelt rate would be left out, and what it prices would cost nothing."""
    if unknown := sorted(set(values) - known):
        raise ValueError(f"{name}: unknown key(s) {unknown}; known: {sorted(known)}")


@dataclass(frozen=True, slots=True, kw_only=True)
class ToolPricing:
    """USD per unit a paid tool's service bills: a request (Brave), a credit (Tavily) (D56).

    The tool reports the units its service billed (``core._tools._billing.bill``); the meter
    charges them at this price, and holds one unit before the call. Like a model's, the price may
    end on a day (``until``, UTC) and give way to another (``then``).
    """

    per_unit: float
    until: date | None = None
    then: ToolPricing | None = None

    def on(self, day: date) -> ToolPricing:
        """The price that applies on ``day``: this one until its ``until``, then the next."""
        price = self
        while price.until is not None and day > price.until and price.then is not None:
            price = price.then
        return price


def _tool_price_of(name: str, values: dict[str, Any]) -> ToolPricing:
    """A ``[tools.<name>]`` entry's price, and the one after its ``until`` (a ``then`` table)."""
    _refuse_unknown(name, values, frozenset({"per_unit", "until", "then"}))
    then = values.get("then")
    until = values.get("until")
    if until is not None and not isinstance(until, date):
        raise ValueError(f"until must be a TOML date (2026-11-21), got {until!r}")
    return ToolPricing(
        per_unit=float(values["per_unit"]),
        until=until,
        then=_tool_price_of(f"{name}.then", then) if isinstance(then, dict) else None,
    )


def _today() -> date:
    """Today in UTC, the day a price is read for (tests fix it)."""
    return datetime.now(UTC).date()


def _price_of(
    name: str, values: dict[str, Any], known: frozenset[str] = _PRICE_KEYS
) -> ModelPricing:
    """A TOML entry's price: its rates, and the price after its ``until`` (a ``then`` table)."""
    _refuse_unknown(name, values, known)
    then = values.get("then")
    until = values.get("until")
    if until is not None and not isinstance(until, date):
        raise ValueError(f"until must be a TOML date (2026-11-21), got {until!r}")
    return ModelPricing(
        **{key: value for key, value in values.items() if key in _RATE_FIELDS},
        until=until,
        then=_price_of(f"{name}.then", then) if isinstance(then, dict) else None,
    )


def _first_rate(*rates: float | None) -> float | None:
    """Return the first explicitly configured rate, preserving valid zeroes."""
    return next((rate for rate in rates if rate is not None), None)


# Held by whoever changes a registry; those who read one never wait.
_WRITING = threading.Lock()
_MATCHES: tuple[PriceMatch, ...] = ("exact", "prefix")


class PricingRegistry:
    """Registry of model pricing. Ships with defaults, fully overridable.

    A model id finds its price by its own entry or as a dated snapshot of one
    (``claude-haiku-4-5-20251001`` → ``claude-haiku-4-5``); a variant such as ``o3-pro`` never
    inherits ``o3``. A prefix entry is an explicit choice, for a family of local models.

    Usage::

        from ai_arch_toolkit.core import ModelPricing, pricing

        cost = pricing.estimate_cost("claude-sonnet-5", input_tokens=1000)
        pricing.register("my-model", ModelPricing(input=1.0, output=2.0))
        pricing.register("llama3", ModelPricing(), match="prefix")  # local: zero, explicitly
        pricing.load("./my_pricing.toml")
        pricing.reset()
    """

    def __init__(self) -> None:
        self._models: dict[str, ModelPricing] = {}  # exact ids and their aliases
        self._tools: dict[str, ToolPricing] = {}  # paid tools, by tool name (D56)
        self._prefixes: dict[str, ModelPricing] = {}  # registered with match="prefix"
        # Memoize lookups: get() is on the settle hot path (once per LLM attempt), and a run
        # reuses the same model string thousands of times. Replaced on any mutation, as the tables
        # are: a thread that reads a price meets the table before the change or after it.
        self._cache: dict[str, ModelPricing | None] = {}
        self._load_defaults()

    def _load_defaults(self) -> None:
        """Load the shipped default pricing TOML."""
        try:
            default_path = Path(__file__).parent / "_default_pricing.toml"
            if default_path.exists():
                self._load_toml(default_path)
        except (OSError, tomllib.TOMLDecodeError):
            logger.warning("Failed to load default pricing table", exc_info=True)

    # ── Registration ──

    def register(self, model: str, pricing: ModelPricing, *, match: PriceMatch = "exact") -> None:
        """Register or override the price of ``model`` and its dated snapshots.

        With ``match="prefix"`` the price covers every id that starts with ``model`` — meant for
        a family of local models. An id's own entry always wins over a prefix.
        """
        with _WRITING:
            self._swap(match, {**self._table(match), model: pricing})

    def unregister(self, model: str) -> None:
        """Remove the entry for ``model``, exact or prefix."""
        with _WRITING:
            for match in _MATCHES:
                table = self._table(match)
                self._swap(match, {name: price for name, price in table.items() if name != model})

    def register_tool(self, name: str, price: ToolPricing) -> None:
        """Register or override the price of the paid tool ``name``, per unit it bills (D56):
        the price of one's own plan, say."""
        with _WRITING:
            self._tools = {**self._tools, name: price}

    def unregister_tool(self, name: str) -> None:
        """Remove the price of the tool ``name``: the meter then counts it free, or its cost as
        unknown when its service bills."""
        with _WRITING:
            self._tools = {known: price for known, price in self._tools.items() if known != name}

    def _table(self, match: PriceMatch) -> dict[str, ModelPricing]:
        if match == "exact":
            return self._models
        if match == "prefix":
            return self._prefixes
        raise ValueError(f"match must be 'exact' or 'prefix', got {match!r}")

    def _swap(self, match: PriceMatch, table: dict[str, ModelPricing]) -> None:
        """Put a whole new table in place of one, which no thread then sees half written."""
        if match == "exact":
            self._models = table
        else:
            self._prefixes = table
        self._cache = {}

    # ── Query ──

    def get(self, model: str, *, on: date | None = None) -> ModelPricing | None:
        """The price of ``model`` on day ``on`` (today, UTC, by default), or ``None`` when it has
        none. The lookup is memoized; the day is applied on every call."""
        cache = self._cache  # before the tables: what an older table says goes to its own cache
        if model not in cache:
            found = lookup(model, self._models, self._prefixes)
            cache[model] = found.value if found is not None else None
        price = cache[model]
        return price.on(on or _today()) if price is not None else None

    def has(self, model: str) -> bool:
        """Check if a model has pricing registered."""
        return self.get(model) is not None

    def list_models(self) -> list[str]:
        """Every registered id, alias and prefix, sorted."""
        return sorted({*self._models, *self._prefixes})

    def get_tool(self, name: str, *, on: date | None = None) -> ToolPricing | None:
        """The price of the paid tool ``name`` on day ``on`` (today, UTC, by default), or
        ``None`` for a tool that costs nothing."""
        price = self._tools.get(name)
        return price.on(on or _today()) if price is not None else None

    def list_tools(self) -> list[str]:
        """Every paid tool with a price, sorted."""
        return sorted(self._tools)

    # ── Cost Estimation ──

    def estimate_cost(
        self,
        model: str,
        input_tokens: int = 0,
        output_tokens: int = 0,
        cache_write_tokens: int = 0,
        cache_read_tokens: int = 0,
        *,
        cache_write_1h_tokens: int = 0,
        is_batch: bool = False,
        is_fast: bool = False,
        image_input_tokens: int = 0,
        image_output_tokens: int = 0,
        image_count: int = 0,
    ) -> float | None:
        """Estimate cost in USD.

        Priority: ``is_fast`` > ``is_batch`` > standard. Long-context variants
        combine with the selected mode when the corresponding rates are configured.
        Image tokens and images are priced apart (see :meth:`_image_cost`). Of the
        ``cache_write_tokens``, the ``cache_write_1h_tokens`` cost twice the input.

        Returns:
            Cost in USD, or ``None`` if no pricing data exists for the model.
        """
        p = self.get(model)
        if p is None:
            return None
        images = self._image_cost(
            p, image_input_tokens, image_output_tokens, image_count, is_batch=is_batch
        )

        per_m = 1_000_000
        total_input = input_tokens + cache_write_tokens + cache_read_tokens

        is_long = p.long_context_threshold is not None and (
            total_input >= p.long_context_threshold
            if p.long_context_inclusive
            else total_input > p.long_context_threshold
        )

        if is_fast and p.fast_input is not None:
            inp = _first_rate(
                p.fast_long_context_input if is_long else None,
                p.fast_input,
                p.input,
            )
            out = _first_rate(
                p.fast_long_context_output if is_long else None,
                p.fast_output,
                p.output,
            )
            cache_write = _first_rate(
                p.fast_long_context_cache_write if is_long else None,
                p.fast_cache_write,
                p.cache_write,
            )
            cache_read = _first_rate(
                p.fast_long_context_cache_read if is_long else None,
                p.fast_cache_read,
                p.cache_read,
            )
        elif is_batch and p.batch_input is not None:
            inp = _first_rate(
                p.batch_long_context_input if is_long else None,
                p.batch_input,
                p.input,
            )
            out = _first_rate(
                p.batch_long_context_output if is_long else None,
                p.batch_output,
                p.output,
            )
            cache_write = _first_rate(
                p.batch_long_context_cache_write if is_long else None,
                p.batch_cache_write,
                p.cache_write,
            )
            cache_read = _first_rate(
                p.batch_long_context_cache_read if is_long else None,
                p.batch_cache_read,
                p.cache_read,
            )
        elif is_long and p.long_context_input is not None:
            inp = p.long_context_input
            out = _first_rate(p.long_context_output, p.output)
            cache_write = _first_rate(p.long_context_cache_write, p.cache_write)
            cache_read = _first_rate(p.long_context_cache_read, p.cache_read)
        else:
            inp = p.input
            out = p.output
            cache_write = p.cache_write
            cache_read = p.cache_read

        # Every input/output branch above has a concrete standard-rate fallback.
        assert inp is not None
        assert out is not None

        total = inp * input_tokens / per_m + out * output_tokens / per_m + images

        # With no rate of their own, cached tokens are plain input: never free.
        write, read = (inp if rate is None else rate for rate in (cache_write, cache_read))
        total += write * (cache_write_tokens - cache_write_1h_tokens) / per_m
        total += _LONG_CACHE_WRITE * inp * cache_write_1h_tokens / per_m
        return total + read * cache_read_tokens / per_m

    @staticmethod
    def _image_cost(
        p: ModelPricing,
        input_tokens: int,
        output_tokens: int,
        count: int,
        *,
        is_batch: bool,
    ) -> float:
        """USD for an image model's image tokens and images, at the batch rates for a batch.

        An image rate left out falls back to the text rate of the same mode; a ``per_image``
        left out is zero.
        """
        per_m = 1_000_000
        batch = is_batch and p.batch_input is not None
        if batch:
            inp = _first_rate(p.batch_image_input, p.image_input, p.batch_input, p.input)
            out = _first_rate(p.batch_image_output, p.image_output, p.batch_output, p.output)
            each = _first_rate(p.batch_per_image, p.per_image)
        else:
            inp = _first_rate(p.image_input, p.input)
            out = _first_rate(p.image_output, p.output)
            each = p.per_image
        return (
            (inp or 0.0) * input_tokens / per_m
            + (out or 0.0) * output_tokens / per_m
            + (each or 0.0) * count
        )

    def price(self, request: OperationRequest, usage: Usage) -> Cost:
        """Turn an operation's facts + observed usage into a typed :class:`Cost`.

        The default :class:`~ai_arch_toolkit.core.Pricer`. A missing table entry yields
        :meth:`Cost.unknown` — never a silent ``$0`` — so an unpriced call fails closed.
        Provider-hosted server tools make the whole cost ``unknown`` because their charge is
        not reflected in the token counts.
        """
        if request.kind == "tool":
            # One unit of a paid tool (what a call holds, D49); the executor charges the units
            # the service billed. A tool without a price costs nothing.
            tool = self.get_tool(str(request.metadata.get("tool", "")))
            return Cost.known(Money.from_usd(tool.per_unit) if tool else Money.zero())
        if request.kind != "llm":
            return Cost.known(Money.zero())  # custom ops carry no token cost here
        if request.has_server_tools:
            return Cost.unknown("provider-hosted server tools have unmetered cost")
        model = request.model
        if model is None:
            return Cost.unknown("operation has no model to price")
        usd = self.estimate_cost(
            model,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cache_write_tokens=usage.cache_write_tokens,
            cache_read_tokens=usage.cache_read_tokens,
            cache_write_1h_tokens=usage.cache_write_1h_tokens,
            image_input_tokens=usage.image_input_tokens,
            image_output_tokens=usage.image_output_tokens,
            image_count=usage.image_count,
        )
        if usd is None:
            return Cost.unknown(f"no pricing for model {model!r}")
        return Cost.known(Money.from_usd(usd))

    # ── Load ──

    def load(self, path: str | Path) -> None:
        """Load pricing from a TOML file. Merges with existing — loaded values win."""
        self._load_toml(Path(path))

    def _load_toml(self, path: Path) -> None:
        """Parse a pricing TOML file and register all entries.

        An entry may list ``aliases`` (other ids with the same price) and ``match = "prefix"``.

        Raises:
            ValueError: An entry has a key that is none of these, nor a rate.
        """
        with open(path, "rb") as f:
            data: dict[str, Any] = tomllib.load(f)

        tools = {
            name: _tool_price_of(f"tools.{name}", values)
            for name, values in data.pop("tools", {}).items()
        }
        models = [
            (
                _price_of(model, values, _PRICE_KEYS | {"aliases", "match"}),
                values.get("match", "exact"),
                (model, *values.get("aliases", ())),
            )
            for model, values in data.items()
            if isinstance(values, dict)
        ]
        # Every entry is read before any is registered: a file that is refused changes nothing.
        for _, match, _ in models:
            self._table(match)
        with _WRITING:
            self._tools = {**self._tools, **tools}
            tables: dict[PriceMatch, dict[str, ModelPricing]] = {
                match: dict(self._table(match)) for match in _MATCHES
            }
            for price, match, names in models:
                tables[match].update(dict.fromkeys(names, price))
            for match, table in tables.items():
                self._swap(match, table)

    def reset(self) -> None:
        """Reset to shipped defaults, discarding all custom registrations."""
        shipped = PricingRegistry()
        with _WRITING:
            self._tools = shipped._tools
            for match in _MATCHES:
                self._swap(match, shipped._table(match))


# ── Module-level singleton ──
pricing = PricingRegistry()


def _estimate_response_cost(model: str, usage: Any, *, is_batch: bool = False) -> float | None:
    """Estimate response cost from a ``Usage``-like object; a batch result at the batch rates."""
    return pricing.estimate_cost(
        model,
        input_tokens=getattr(usage, "input_tokens", 0),
        output_tokens=getattr(usage, "output_tokens", 0),
        cache_write_tokens=getattr(usage, "cache_write_tokens", 0),
        cache_read_tokens=getattr(usage, "cache_read_tokens", 0),
        cache_write_1h_tokens=getattr(usage, "cache_write_1h_tokens", 0),
        is_batch=is_batch,
        image_input_tokens=getattr(usage, "image_input_tokens", 0),
        image_output_tokens=getattr(usage, "image_output_tokens", 0),
        image_count=getattr(usage, "image_count", 0),
    )


def estimate_cost(
    model: str,
    input_tokens: int = 0,
    output_tokens: int = 0,
    cache_write_tokens: int = 0,
    cache_read_tokens: int = 0,
    *,
    cache_write_1h_tokens: int = 0,
    is_batch: bool = False,
    is_fast: bool = False,
    image_input_tokens: int = 0,
    image_output_tokens: int = 0,
    image_count: int = 0,
) -> float | None:
    """Convenience wrapper around the global pricing registry."""
    return pricing.estimate_cost(
        model,
        input_tokens,
        output_tokens,
        cache_write_tokens,
        cache_read_tokens,
        cache_write_1h_tokens=cache_write_1h_tokens,
        is_batch=is_batch,
        is_fast=is_fast,
        image_input_tokens=image_input_tokens,
        image_output_tokens=image_output_tokens,
        image_count=image_count,
    )
