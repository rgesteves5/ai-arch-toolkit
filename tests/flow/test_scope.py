"""Tests for Scope and apply_scope."""

from __future__ import annotations

import pytest

from ai_arch_toolkit.core import Response, Result, State, Step, user
from ai_arch_toolkit.core._state import StateSnapshot
from ai_arch_toolkit.toolkit.agents import Agent
from ai_arch_toolkit.toolkit.budget import BudgetPolicy
from ai_arch_toolkit.toolkit.flow import Flow, FlowStep
from ai_arch_toolkit.toolkit.flow._scope import Scope, apply_scope
from tests.fake_provider import MODEL, USAGE, fake_llm


class TestScope:
    def test_include_overlap_raises(self) -> None:
        with pytest.raises(ValueError, match="must not overlap"):
            Scope(include=frozenset({"a"}), exclude=frozenset({"a"}))

    def test_no_overlap_ok(self) -> None:
        Scope(include=frozenset({"a"}), exclude=frozenset({"b"}))


class TestApplyScope:
    def test_none_scope_passthrough(self) -> None:
        data = {"current": {"x": 1}, "operational": {}, "persistent": {}, "world": {}}
        snap = StateSnapshot.from_dict(data)
        result = apply_scope(snap, None)
        assert result["x"] == 1

    def test_include_filter(self) -> None:
        snap = StateSnapshot.from_dict(
            {
                "current": {"a": 1, "b": 2},
                "operational": {"c": 3, "a": 10},
                "persistent": {},
                "world": {},
            }
        )
        scope = Scope(include=frozenset({"a"}))
        result = apply_scope(snap, scope)
        assert "a" in result
        assert "b" not in result
        assert "c" not in result
        # current layer's 'a' wins
        assert result["a"] == 1

    def test_exclude_filter(self) -> None:
        snap = StateSnapshot.from_dict(
            {
                "current": {"a": 1, "b": 2},
                "operational": {},
                "persistent": {},
                "world": {},
            }
        )
        scope = Scope(exclude=frozenset({"b"}))
        result = apply_scope(snap, scope)
        assert "a" in result
        assert "b" not in result

    def test_per_layer_filtering(self) -> None:
        snap = StateSnapshot.from_dict(
            {
                "current": {"x": 1},
                "operational": {"x": 2, "y": 3},
                "persistent": {"x": 4, "z": 5},
                "world": {},
            }
        )
        scope = Scope(include=frozenset({"x"}))
        result = apply_scope(snap, scope)
        # x exists in current, operational, persistent — all filtered independently
        assert result["x"] == 1  # current wins
        assert "y" not in result
        assert "z" not in result
        # Check that operational layer still has x
        assert "x" in result.operational

    def test_transform(self) -> None:
        snap = StateSnapshot.from_dict(
            {
                "current": {"count": 5},
                "operational": {},
                "persistent": {},
                "world": {},
            }
        )
        scope = Scope(transform={"count": lambda v: v * 2})
        result = apply_scope(snap, scope)
        assert result["count"] == 10

    def test_transform_per_layer(self) -> None:
        snap = StateSnapshot.from_dict(
            {
                "current": {"x": 1},
                "operational": {"x": 2},
                "persistent": {},
                "world": {},
            }
        )
        scope = Scope(transform={"x": lambda v: v + 100})
        result = apply_scope(snap, scope)
        assert result.current["x"] == 101
        assert result.operational["x"] == 102

    def test_enrich(self) -> None:
        snap = StateSnapshot.from_dict(
            {
                "current": {},
                "operational": {"a": 1, "b": 2},
                "persistent": {},
                "world": {},
            }
        )
        scope = Scope(enrich={"total": lambda s: s.get("a", 0) + s.get("b", 0)})
        result = apply_scope(snap, scope)
        assert result["total"] == 3
        # Enriched values go into current layer
        assert "total" in result.current

    def test_combined_include_transform_enrich(self) -> None:
        snap = StateSnapshot.from_dict(
            {
                "current": {},
                "operational": {"price": 100, "tax": 10, "secret": "hidden"},
                "persistent": {},
                "world": {},
            }
        )
        scope = Scope(
            include=frozenset({"price", "tax"}),
            transform={"price": lambda v: v * 1.1},
            enrich={"label": lambda s: "processed"},
        )
        result = apply_scope(snap, scope)
        assert "secret" not in result
        assert result["price"] == pytest.approx(110.0)
        assert result["tax"] == 10
        assert result["label"] == "processed"


class TestEnrichSeesWhatTheStepSees:
    def test_enrich_cannot_read_an_excluded_key(self) -> None:
        snap = StateSnapshot.from_dict(
            {"current": {}, "operational": {}, "persistent": {}, "world": {"api_key": "sk-SECRET"}}
        )
        scope = Scope(exclude=frozenset({"api_key"}), enrich={"leak": lambda s: s.get("api_key")})

        result = apply_scope(snap, scope)

        assert result.get("api_key") is None
        assert result["leak"] is None

    def test_enrich_cannot_read_a_key_outside_include(self) -> None:
        snap = StateSnapshot.from_dict(
            {"current": {}, "operational": {"x": 1, "y": 2}, "persistent": {}, "world": {}}
        )
        scope = Scope(include=frozenset({"x"}), enrich={"y_copy": lambda s: s.get("y")})

        result = apply_scope(snap, scope)

        assert result["y_copy"] is None

    def test_enrich_sees_transformed_values(self) -> None:
        snap = StateSnapshot.from_dict(
            {"current": {}, "operational": {"n": 1}, "persistent": {}, "world": {}}
        )
        scope = Scope(
            transform={"n": lambda v: v * 10}, enrich={"n_plus_one": lambda s: s["n"] + 1}
        )

        result = apply_scope(snap, scope)

        assert result["n_plus_one"] == 11

    def test_enrichers_do_not_see_each_other(self) -> None:
        snap = StateSnapshot.from_dict(
            {"current": {}, "operational": {}, "persistent": {}, "world": {}}
        )
        scope = Scope(enrich={"a": lambda s: 1, "b": lambda s: s.get("a")})

        result = apply_scope(snap, scope)

        assert result["a"] == 1
        assert result["b"] is None


async def test_a_nested_flows_scope_runs_once_per_step() -> None:
    seen: list[int] = []

    async def read(snap: StateSnapshot) -> Result:
        seen.append(snap["count"])
        return Result(value=snap["count"])

    scope = Scope(transform={"count": lambda count: count + 1})
    inner = Flow(Step(name="read", fn=read), name="inner", scope=scope)

    await inner.run(State(operational={"count": 0}))
    await Flow(inner, name="outer").run(State(operational={"count": 0}))
    await Flow(Agent.from_flow(inner, init_state={"count": 0}).as_step(task=str)).run(State())

    assert seen == [1, 1, 1]


async def test_the_outer_flows_default_scope_does_not_reach_a_nested_flow_that_has_its_own() -> (
    None
):
    async def read(snap: StateSnapshot) -> Result:
        return Result(value=sorted(snap.keys()))

    inner = Flow(Step(name="read", fn=read), name="inner", scope=Scope(exclude=frozenset({"a"})))
    outer = Flow(inner, name="outer", scope=Scope(exclude=frozenset({"b"})))

    result = await outer.run(State(operational={"a": 1, "b": 2, "c": 3}))

    assert result.results["inner"].value == ["b", "c"]


async def test_a_call_made_by_a_scope_or_a_condition_is_metered() -> None:
    llm, provider = fake_llm(Response(text="short", usage=USAGE, model=MODEL))

    def shorten(_text: str) -> str:
        return llm.complete_sync([user("shorten")]).text

    async def read(snap: StateSnapshot) -> Result:
        return Result(value=snap["text"])

    flow = Flow(
        FlowStep(
            step=Step(name="read", fn=read, scope=Scope(transform={"text": shorten})),
            when=lambda _: bool(llm.complete_sync([user("run it?")]).text),
        ),
        name="f",
        max_iterations=1,
    )

    result = await flow.run(State(operational={"text": "long"}))
    assert result.meter is not None
    assert (provider.calls, result.meter.llm_calls) == (2, 2)

    denied = await flow.run(
        State(operational={"text": "long"}), budget_policy=BudgetPolicy(max_llm_calls=1)
    )
    assert "budget_exceeded" in denied.results
    assert provider.calls == 3
