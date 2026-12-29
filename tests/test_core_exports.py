"""Tests for ai_arch_toolkit.core exports."""

from __future__ import annotations

import inspect
from types import ModuleType

import pytest

import ai_arch_toolkit
import ai_arch_toolkit.core as core
import ai_arch_toolkit.core._tools as core_tools
import ai_arch_toolkit.toolkit as toolkit
import ai_arch_toolkit.toolkit.agents
import ai_arch_toolkit.toolkit.flow
import ai_arch_toolkit.toolkit.memory


def test_core_exports_tool_helpers() -> None:
    assert hasattr(core, "tool")
    assert hasattr(core, "infer_schema")
    assert hasattr(core, "prepare_tools")


def test_core_exports_pricing() -> None:
    assert hasattr(core, "pricing")
    custom = core.PricingRegistry()
    custom.register("custom-model", core.ModelPricing(input=1.0, output=2.0))
    assert custom.has("custom-model")
    assert not custom.has("custom-model-v1")  # a variant is another model
    cost = core.pricing.estimate_cost("unknown-model", input_tokens=123)
    assert cost is None


@pytest.mark.parametrize("module", [core, ai_arch_toolkit], ids=lambda m: m.__name__)
@pytest.mark.parametrize(
    "name", ["ModelCapabilities", "ModelCatalog", "Provenance", "model_catalog"]
)
def test_the_model_catalog_is_exported(module: ModuleType, name: str) -> None:
    assert name in module.__all__, f"{name} is missing from {module.__name__}.__all__"
    assert getattr(module, name) is getattr(core, name)


def test_the_model_catalog_is_apart_from_pricing() -> None:
    caps = core.model_catalog.get("claude-haiku-4-5-20251001")  # a dated snapshot
    assert caps is not None and caps.model == "claude-haiku-4-5"
    variant = core.model_catalog.get("claude-haiku-4-5-turbo")  # a variant is another model:
    assert variant is not None and variant.model == "claude-haiku-4-5-turbo"
    assert variant.context_window is None  # its adapter's facts, never Haiku 4.5's entry
    assert core.pricing.get("claude-haiku-4-5") is not None


# Everything needed to write a custom gate for ToolGroup(gates=[...]) without reaching into `_…`.
_GATE_SURFACE = [
    "ExecutionContext",
    "GateBlock",
    "GateDryRun",
    "GateModify",
    "GateResult",
    "ToolGate",
]


@pytest.mark.parametrize("module", [core_tools, core, ai_arch_toolkit], ids=lambda m: m.__name__)
@pytest.mark.parametrize("name", _GATE_SURFACE)
def test_gate_surface_is_exported(module: ModuleType, name: str) -> None:
    assert hasattr(module, name), f"{name} is not importable from {module.__name__}"
    assert name in module.__all__, f"{name} is missing from {module.__name__}.__all__"


@pytest.mark.parametrize("module", [core_tools, core, ai_arch_toolkit], ids=lambda m: m.__name__)
def test_range_is_exported_for_tool_authors(module: ModuleType) -> None:
    assert "Range" in module.__all__
    assert module.Range is core_tools.Range


@pytest.mark.parametrize("module", [core_tools, core, ai_arch_toolkit], ids=lambda m: m.__name__)
def test_tool_from_schema_is_exported(module: ModuleType) -> None:
    assert "tool_from_schema" in module.__all__
    assert module.tool_from_schema is core_tools.tool_from_schema


def test_custom_gate_built_from_public_imports_blocks_a_call() -> None:
    from ai_arch_toolkit import (
        ExecutionContext,
        GateBlock,
        GateResult,
        ToolCall,
        ToolGate,
        ToolGroup,
        tool,
    )

    @tool(capability="write")
    def save_note(text: str) -> str:
        """Save a note."""
        return f"saved {text}"

    @tool
    def read_notes() -> str:
        """Read all notes."""
        return "no notes"

    class ReadOnlyGate:
        def check_sync(self, ctx: ExecutionContext) -> GateResult | None:
            if ctx.definition.policy.capability == "write":
                return GateBlock(error_type="dangerous_tool_blocked", message="Read-only mode.")
            return None

        async def check(self, ctx: ExecutionContext) -> GateResult | None:
            return self.check_sync(ctx)

    gate = ReadOnlyGate()
    assert isinstance(gate, ToolGate)

    group = ToolGroup(save_note, read_notes, gates=[gate])
    blocked = group.execute(ToolCall(id="t1", name="save_note", input={"text": "hi"}))
    assert blocked.ok is False
    assert blocked.error is not None
    assert blocked.error.type == "dangerous_tool_blocked"
    assert blocked.error.message == "Read-only mode."

    allowed = group.execute(ToolCall(id="t2", name="read_notes", input={}))
    assert allowed.ok is True
    assert allowed.value == "no notes"


def test_the_recommended_entry_points_are_at_the_top() -> None:
    for name in ("Agent", "ReasoningSpec", "generate_review_flow", "SharedBudget"):
        assert name in ai_arch_toolkit.__all__
        assert getattr(ai_arch_toolkit, name) is not None


@pytest.mark.parametrize(
    "module",
    [ai_arch_toolkit, core, toolkit, toolkit.agents, toolkit.flow, toolkit.memory],
    ids=lambda m: m.__name__,
)
def test_every_exported_name_exists_and_comes_once(module: ModuleType) -> None:
    assert len(module.__all__) == len(set(module.__all__))
    assert [name for name in module.__all__ if not hasattr(module, name)] == []


# What the toolkit itself awaits, or a caller only meets inside a loop: hooks, adapters, backends,
# indexes, and the ends of an async iteration.
_NO_SYNC_NEEDED = ("abefore", "aafter", "aclose")
_CALLED_BY_THE_TOOLKIT = ("BaseProvider", "NetworkXBackend", "BruteForceIndex")


def test_every_coroutine_a_person_calls_has_a_sync_form() -> None:
    missing: list[str] = []
    for module in (ai_arch_toolkit, core, toolkit, toolkit.agents, toolkit.flow, toolkit.memory):
        for name in module.__all__:
            found = getattr(module, name)
            if inspect.iscoroutinefunction(found):
                sync_forms = (f"{name}_sync", name.removeprefix("async_"))
                if not any(form != name and hasattr(module, form) for form in sync_forms):
                    missing.append(name)
            elif inspect.isclass(found) and name not in _CALLED_BY_THE_TOOLKIT:
                if getattr(found, "_is_protocol", False):
                    continue
                missing += [
                    f"{name}.{method}"
                    for method, function in inspect.getmembers(found, inspect.iscoroutinefunction)
                    if not method.startswith(("_", *_NO_SYNC_NEEDED))
                    and not hasattr(found, f"{method}_sync")
                    and not (
                        method.startswith("async_")
                        and hasattr(found, method.removeprefix("async_"))
                    )
                ]

    assert sorted(set(missing)) == []
