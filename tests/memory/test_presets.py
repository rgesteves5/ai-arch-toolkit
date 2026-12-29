"""Tests for memory presets."""

from __future__ import annotations

import pytest

from ai_arch_toolkit.toolkit.memory._presets import cognitive
from ai_arch_toolkit.toolkit.memory._views import SimilarityView, TemporalView
from ai_arch_toolkit.toolkit.memory.graph import NetworkXBackend
from ai_arch_toolkit.toolkit.memory.graph._store import GraphStore
from tests.memory.conftest import make_node


class TestCognitivePreset:
    async def test_views(self):
        store = GraphStore(NetworkXBackend())
        preset = cognitive(store)
        assert "semantic" in preset.views
        assert "episodic" in preset.views
        assert "procedural" in preset.views
        assert "relations" in preset.views
        assert "properties" in preset.views
        assert isinstance(preset["episodic"], TemporalView)
        assert isinstance(preset["semantic"], SimilarityView)

    async def test_getitem(self):
        store = GraphStore(NetworkXBackend())
        preset = cognitive(store)
        view = preset["semantic"]
        assert view is not None


class TestConsolidate:
    async def test_dedup(self):
        store = GraphStore(NetworkXBackend())
        await store.add(make_node(id="a", content={"text": "hello"}))
        await store.add(make_node(id="b", content={"text": "hello"}))
        await store.add(make_node(id="c", content={"text": "world"}))
        preset = cognitive(store)
        removed = await preset.consolidate()
        assert removed == 1
        assert await store.count() == 2

    async def test_what_differs_in_anything_stays(self):
        store = GraphStore(NetworkXBackend())
        for name, kind, content in (
            ("milk", "fact", {"items": ["milk"]}),
            ("bread", "fact", {"items": ["bread"]}),
            ("rule", "rule", {"items": ["milk"]}),
            ("one", "fact", {"n": 1}),
            ("text", "fact", {"n": "1"}),
            ("true", "fact", {"n": True}),
            ("joined", "fact", {"a": "1|b=2"}),
            ("apart", "fact", {"a": "1", "b": "2"}),
            ("empty", "fact", {}),
            ("empty too", "fact", {}),
        ):
            await store.add(make_node(id=name, type=kind, content=content))

        assert await cognitive(store).consolidate() == 0

    async def test_the_order_of_the_keys_is_no_difference(self):
        store = GraphStore(NetworkXBackend())
        await store.add(make_node(id="a", content={"x": [1], "y": 2}))
        await store.add(make_node(id="b", content={"y": 2, "x": [1]}))

        assert await cognitive(store).consolidate() == 1

    async def test_the_one_that_stays_takes_the_edges(self):
        store = GraphStore(NetworkXBackend())
        for name, text in (("a", "same"), ("b", "same"), ("c", "other"), ("d", "more")):
            await store.add(make_node(id=name, content={"text": text}))
        await store.connect("a", "c", "KNOWS")
        await store.connect("b", "c", "KNOWS", weight=9)  # "a" has it already
        await store.connect("b", "d", "KNOWS", metadata={"since": 2020})
        await store.connect("d", "b", "LIKES")
        await store.connect("a", "b", "NEXT")  # would tie "a" to itself

        assert await cognitive(store).consolidate() == 1

        edges = {(e.source, e.target, e.relation): e for e in await store.edges("a")}
        assert set(edges) == {("a", "c", "KNOWS"), ("a", "d", "KNOWS")}
        assert edges["a", "c", "KNOWS"].weight == 1.0
        assert edges["a", "d", "KNOWS"].metadata == {"since": 2020}
        assert [(e.target, e.relation) for e in await store.edges("d")] == [("a", "LIKES")]

    def test_it_has_a_sync_wrapper(self):
        assert cognitive(GraphStore(NetworkXBackend())).consolidate_sync() == 0


class TestViewOfAKind:
    def test_a_view_comes_as_the_kind_it_is(self):
        preset = cognitive(GraphStore(NetworkXBackend()))

        assert preset.view("semantic", SimilarityView).find_sync("cat") == []
        with pytest.raises(TypeError, match="'semantic' is a SimilarityView, not a TemporalView"):
            preset.view("semantic", TemporalView)
