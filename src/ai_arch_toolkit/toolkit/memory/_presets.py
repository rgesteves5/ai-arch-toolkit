"""Pre-configured view bundles for common memory patterns."""

from __future__ import annotations

import json
from collections.abc import KeysView
from dataclasses import dataclass, field
from typing import Any

from ai_arch_toolkit.core._sync import _run_sync
from ai_arch_toolkit.toolkit.memory._views import (
    PropertyView,
    RelationalView,
    SimilarityView,
    TemporalView,
)
from ai_arch_toolkit.toolkit.memory.graph._store import GraphStore

type _AnyView = TemporalView | SimilarityView | RelationalView | PropertyView


@dataclass(frozen=True, slots=True, kw_only=True)
class MemoryPreset:
    """A named bundle of views over a GraphStore."""

    store: GraphStore
    views: dict[str, _AnyView] = field(default_factory=dict)

    def __getitem__(self, key: str) -> _AnyView:
        return self.views[key]

    def view[V: _AnyView](self, key: str, kind: type[V]) -> V:
        """The view named ``key``, as the ``kind`` it is, so its own methods type-check:
        ``preset.view("semantic", SimilarityView).find("...")``.

        Raises:
            TypeError: It is a view of another kind.
        """
        found = self.views[key]
        if not isinstance(found, kind):
            raise TypeError(f"view {key!r} is a {type(found).__name__}, not a {kind.__name__}")
        return found

    def keys(self) -> KeysView[str]:
        return self.views.keys()

    async def consolidate(self) -> int:
        """Remove the nodes that repeat another: the same type and the same content, whole.

        The first one stays, and takes the edges of those removed. A node with no content repeats
        nothing. Returns how many were removed.
        """
        seen: dict[tuple[str, str], str] = {}  # type and content → node_id
        removed = 0
        for node in await self.store.list():
            if not node.content:
                continue
            kept = seen.setdefault((node.type, _content_key(node.content)), node.id)
            if kept != node.id:
                await self._take_edges(node.id, kept)
                await self.store.remove(node.id)
                removed += 1
        return removed

    def consolidate_sync(self) -> int:
        """Sync wrapper around :meth:`consolidate`."""
        return _run_sync(self.consolidate())

    async def _take_edges(self, duplicate: str, kept: str) -> None:
        """Give ``kept`` the edges of ``duplicate``, but for one it has already, or that would tie
        it to itself."""
        for edge in await self.store.edges(duplicate, direction="both"):
            source = kept if edge.source == duplicate else edge.source
            target = kept if edge.target == duplicate else edge.target
            held = await self.store.edges(source, direction="out", relation=edge.relation)
            if source != target and all(other.target != target for other in held):
                await self.store.connect(
                    source, target, edge.relation, weight=edge.weight, metadata=edge.metadata
                )


def _content_key(content: dict[str, Any]) -> str:
    """The whole content as text, whatever the order of its keys: 1, "1" and true differ."""
    try:
        return json.dumps(content, sort_keys=True, default=repr)
    except TypeError:  # keys that do not sort together
        return repr(content)


def cognitive(store: GraphStore) -> MemoryPreset:
    """Human-inspired memory preset: semantic, episodic, procedural.

    Views:
        - semantic: SimilarityView for facts
        - episodic: TemporalView for events
        - procedural: SimilarityView for rules
        - relations: RelationalView (all types)
        - properties: PropertyView (all types)
    """
    return MemoryPreset(
        store=store,
        views={
            "semantic": SimilarityView(store, node_type="fact"),
            "episodic": TemporalView(store, node_type="event"),
            "procedural": SimilarityView(store, node_type="rule"),
            "relations": RelationalView(store),
            "properties": PropertyView(store),
        },
    )


def conversational(store: GraphStore) -> MemoryPreset:
    """Conversational memory preset: history, preferences, knowledge.

    Views:
        - history: TemporalView for interactions
        - preferences: PropertyView for preferences
        - knowledge: SimilarityView for facts
    """
    return MemoryPreset(
        store=store,
        views={
            "history": TemporalView(store, node_type="interaction"),
            "preferences": PropertyView(store, node_type="preference"),
            "knowledge": SimilarityView(store, node_type="fact"),
        },
    )
