"""Vector index protocol and brute-force default implementation."""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from ai_arch_toolkit.toolkit.memory._types import NodeID

logger = logging.getLogger(__name__)


@runtime_checkable
class VectorIndex(Protocol):
    """Protocol for vector similarity indices."""

    async def add(self, node_id: NodeID, embedding: list[float]) -> None: ...

    async def update(self, node_id: NodeID, embedding: list[float]) -> None: ...

    async def remove(self, node_id: NodeID) -> None: ...

    async def search(
        self, embedding: list[float], *, k: int = 5
    ) -> Sequence[tuple[NodeID, float]]: ...

    async def count(self) -> int: ...


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two vectors."""
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


class BruteForceIndex:
    """In-memory brute-force cosine similarity index.

    Good for up to ~5K nodes. Pure stdlib, no numpy required. A vector of another length than the
    query's, made by another embedding model, compares with nothing: the search leaves it out, and
    says so once in the log.
    """

    __slots__ = ("_store", "_warned")

    def __init__(self) -> None:
        self._store: dict[NodeID, list[float]] = {}
        self._warned = False

    async def add(self, node_id: NodeID, embedding: list[float]) -> None:
        self._store[node_id] = embedding

    async def update(self, node_id: NodeID, embedding: list[float]) -> None:
        self._store[node_id] = embedding

    async def remove(self, node_id: NodeID) -> None:
        self._store.pop(node_id, None)

    async def search(
        self, embedding: list[float], *, k: int = 5
    ) -> Sequence[tuple[NodeID, float]]:
        scored = [
            (nid, _cosine_similarity(embedding, emb))
            for nid, emb in self._store.items()
            if len(emb) == len(embedding)
        ]
        if len(scored) < len(self._store) and not self._warned:
            self._warned = True
            logger.warning(
                "%d of %d memories have an embedding of another length than the query's: another "
                "model made them, and no search finds them until their content is set again "
                "(store.update(id, content=...)), which embeds it anew",
                len(self._store) - len(scored),
                len(self._store),
            )
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:k]

    async def count(self) -> int:
        return len(self._store)
