"""What both graph facades share: nodes, edges, bulk ops, the saved shape and sync wrappers.

``Graph`` (general purpose) and the memory ``GraphStore`` differ in what a node is and in what
happens around a write (embeddings, access tracking, a vector index), not in how nodes and edges
reach a backend. That part lives here once, generic in the node type, so each facade's backend is
typed by its own nodes.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, ClassVar, Protocol

from ai_arch_toolkit.core._persistence import atomic_write_json
from ai_arch_toolkit.core._sync import _run_sync
from ai_arch_toolkit.core.graph._backends import GraphAlgorithms
from ai_arch_toolkit.core.graph._types import Direction, Edge, Node, NodeID, NodeType


class NodeStore[N](Protocol):
    """The node, edge and traversal surface a graph backend offers, typed by its nodes."""

    async def add_node(self, node: N) -> None: ...

    async def get_node(self, node_id: NodeID) -> N | None: ...

    async def update_node(self, node_id: NodeID, **attrs: object) -> N | None: ...

    async def remove_node(self, node_id: NodeID) -> bool: ...

    async def list_nodes(
        self, *, type: NodeType | None = None, limit: int | None = None
    ) -> Sequence[N]: ...

    async def count_nodes(self, *, type: NodeType | None = None) -> int: ...

    async def add_edge(self, edge: Edge) -> None: ...

    async def get_edges(
        self, node_id: NodeID, *, direction: Direction = "out", relation: str | None = None
    ) -> Sequence[Edge]: ...

    async def remove_edge(self, source: NodeID, target: NodeID, relation: str) -> bool: ...

    async def neighbors(
        self, node_id: NodeID, *, depth: int = 1, relation: str | None = None
    ) -> Sequence[N]: ...

    async def clear(self, *, type: NodeType | None = None) -> int: ...


class GraphFacade[N: Node[Any]](ABC):
    """Nodes and edges over a backend, which alone says what the graph holds: two facades may share
    one, and either sees what the other wrote.

    A subclass overrides the operations around which it does more, and gives its node's saved shape
    (``_node_record``).
    """

    __slots__ = ("_store",)

    _schema_version: ClassVar[int] = 1

    def __init__(self, store: NodeStore[N]) -> None:
        self._store = store

    @property
    def has_algorithms(self) -> bool:
        return isinstance(self._store, GraphAlgorithms)

    # --- Nodes ---

    async def add(self, node: N) -> N:
        """Add a node to the graph."""
        await self._store.add_node(node)
        return node

    async def get(self, node_id: NodeID) -> N | None:
        """Get a node by ID."""
        return await self._store.get_node(node_id)

    async def update(self, node_id: NodeID, **attrs: Any) -> N | None:
        """Update node attributes."""
        return await self._store.update_node(node_id, **attrs)

    async def remove(self, node_id: NodeID) -> bool:
        """Remove a node."""
        return await self._store.remove_node(node_id)

    async def list(self, *, type: NodeType | None = None, limit: int | None = None) -> Sequence[N]:
        """List nodes (of one type, or all), in the backend's order: the first ``limit``."""
        return await self._store.list_nodes(type=type, limit=limit)

    async def count(self, *, type: NodeType | None = None) -> int:
        """Count nodes (of one type, or all)."""
        return await self._store.count_nodes(type=type)

    async def clear(self, *, type: NodeType | None = None) -> int:
        """Clear nodes (of one type, or all)."""
        return await self._store.clear(type=type)

    async def add_many(self, nodes: Sequence[N]) -> int:
        """Add multiple nodes. Returns count added."""
        for node in nodes:
            await self.add(node)
        return len(nodes)

    async def remove_many(self, node_ids: Sequence[NodeID]) -> int:
        """Remove multiple nodes. Returns count removed."""
        return sum([await self.remove(node_id) for node_id in node_ids])

    # --- Edges ---

    async def connect(
        self,
        source: NodeID,
        target: NodeID,
        relation: str,
        *,
        weight: float = 1.0,
        metadata: dict[str, Any] | None = None,
    ) -> Edge:
        """Create an edge between two nodes."""
        edge = Edge(
            source=source,
            target=target,
            relation=relation,
            weight=weight,
            metadata=metadata or {},
        )
        await self._store.add_edge(edge)
        return edge

    async def edges(
        self, node_id: NodeID, *, direction: Direction = "out", relation: str | None = None
    ) -> Sequence[Edge]:
        return await self._store.get_edges(node_id, direction=direction, relation=relation)

    async def disconnect(self, source: NodeID, target: NodeID, relation: str) -> bool:
        return await self._store.remove_edge(source, target, relation)

    async def neighbors(
        self, node_id: NodeID, *, depth: int = 1, relation: str | None = None
    ) -> Sequence[N]:
        return await self._store.neighbors(node_id, depth=depth, relation=relation)

    # --- Persistence ---

    async def to_dict(self) -> dict[str, Any]:
        """Serialize all nodes and edges to a dict."""
        nodes = await self._store.list_nodes()
        edges: list[dict[str, Any]] = []
        for node in nodes:
            for edge in await self._store.get_edges(node.id, direction="out"):
                edges.append(
                    {
                        "source": edge.source,
                        "target": edge.target,
                        "relation": edge.relation,
                        "weight": edge.weight,
                        "metadata": edge.metadata,
                    }
                )
        return {
            "schema_version": self._schema_version,
            "nodes": [self._node_record(node) for node in nodes],
            "edges": edges,
        }

    async def save(self, path: str | Path) -> None:
        """Save the graph to a JSON file."""
        atomic_write_json(path, await self.to_dict())

    @abstractmethod
    def _node_record(self, node: N) -> dict[str, Any]:
        """One node as a saved graph holds it."""

    # --- Sync wrappers ---

    def add_sync(self, node: N) -> N:
        return _run_sync(self.add(node))

    def get_sync(self, node_id: NodeID) -> N | None:
        return _run_sync(self.get(node_id))

    def update_sync(self, node_id: NodeID, **attrs: Any) -> N | None:
        return _run_sync(self.update(node_id, **attrs))

    def remove_sync(self, node_id: NodeID) -> bool:
        return _run_sync(self.remove(node_id))

    def list_sync(self, *, type: NodeType | None = None, limit: int | None = None) -> Sequence[N]:
        return _run_sync(self.list(type=type, limit=limit))

    def count_sync(self, *, type: NodeType | None = None) -> int:
        return _run_sync(self.count(type=type))

    def clear_sync(self, *, type: NodeType | None = None) -> int:
        return _run_sync(self.clear(type=type))

    def add_many_sync(self, nodes: Sequence[N]) -> int:
        return _run_sync(self.add_many(nodes))

    def remove_many_sync(self, node_ids: Sequence[NodeID]) -> int:
        return _run_sync(self.remove_many(node_ids))

    def connect_sync(
        self,
        source: NodeID,
        target: NodeID,
        relation: str,
        *,
        weight: float = 1.0,
        metadata: dict[str, Any] | None = None,
    ) -> Edge:
        return _run_sync(self.connect(source, target, relation, weight=weight, metadata=metadata))

    def edges_sync(
        self, node_id: NodeID, *, direction: Direction = "out", relation: str | None = None
    ) -> Sequence[Edge]:
        return _run_sync(self.edges(node_id, direction=direction, relation=relation))

    def disconnect_sync(self, source: NodeID, target: NodeID, relation: str) -> bool:
        return _run_sync(self.disconnect(source, target, relation))

    def neighbors_sync(
        self, node_id: NodeID, *, depth: int = 1, relation: str | None = None
    ) -> Sequence[N]:
        return _run_sync(self.neighbors(node_id, depth=depth, relation=relation))

    def to_dict_sync(self) -> dict[str, Any]:
        return _run_sync(self.to_dict())

    def save_sync(self, path: str | Path) -> None:
        return _run_sync(self.save(path))


def edges_from(records: Sequence[dict[str, Any]]) -> list[Edge]:
    """The edges of a saved graph (checked by ``check_payload``)."""
    return [
        Edge(
            source=record["source"],
            target=record["target"],
            relation=record["relation"],
            weight=record.get("weight", 1.0),
            metadata=record.get("metadata", {}),
        )
        for record in records
    ]


def check_payload(
    data: dict[str, Any],
    label: str,
    max_version: int,
    check_node: Callable[[int, dict[str, Any]], None],
) -> None:
    """Check a saved graph: its version, its node records (each with ``check_node``), its edges.

    Raises:
        ValueError: The first thing wrong, named with ``label`` ("Graph", "Memory graph").
    """
    version = data.get("schema_version", 0)
    if not isinstance(version, int):
        raise ValueError(f"{label} payload schema_version must be an integer")
    if version > max_version:
        msg = f"Unsupported {label.lower()} schema_version {version}; "
        raise ValueError(msg + f"maximum supported is {max_version}")
    if version < 0:
        raise ValueError(f"Unsupported {label.lower()} schema_version {version}")
    nodes, edges = data.get("nodes"), data.get("edges")
    if not isinstance(nodes, list):
        raise ValueError(f"{label} payload must contain a 'nodes' list")
    if not isinstance(edges, list):
        raise ValueError(f"{label} payload must contain an 'edges' list")
    for index, node in enumerate(nodes):
        if not isinstance(node, dict):
            raise ValueError(f"{label} node at index {index} must be an object")
        check_node(index, node)
    for index, edge in enumerate(edges):
        _check_edge(edge, index, label)


def _check_edge(edge: object, index: int, label: str) -> None:
    if not isinstance(edge, dict):
        raise ValueError(f"{label} edge at index {index} must be an object")
    for field in ("source", "target", "relation"):
        if field not in edge:
            raise ValueError(f"{label} edge at index {index} missing required field {field!r}")
    if "metadata" in edge and not isinstance(edge["metadata"], dict):
        raise ValueError(f"{label} edge at index {index} metadata must be an object")
