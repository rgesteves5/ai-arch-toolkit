"""Memory tools — ToolGroup for agent-driven memory operations."""

from __future__ import annotations

from typing import Annotated

from ai_arch_toolkit.core._parts import json_text
from ai_arch_toolkit.core._tools import Range, ToolFailure, ToolGroup
from ai_arch_toolkit.core._tools._decorator import tool
from ai_arch_toolkit.toolkit.memory._types import Node
from ai_arch_toolkit.toolkit.memory.graph._store import GraphStore


def memory_tools(store: GraphStore) -> ToolGroup:
    """Create a ToolGroup with memory CRUD tools bound to a GraphStore.

    Tools:
        - remember: Store a new memory node
        - recall: Search for relevant memories
        - explore_memory: Get a node and its neighbors
        - forget_memory: Remove a memory node

    Each declares the capability ``memory``, and the two that write a medium risk, so a gate can
    hold them: none asks for approval by itself.

    A node that does not exist is a ``not_found`` failure; any error of the store reaches the
    executor, which returns it as a failed result.
    """

    @tool(capability="memory", risk_level="medium")
    async def remember(
        text: str,
        node_type: str = "fact",
        source: str = "agent_inferred",
        subject: str = "",
    ) -> str:
        """Store a new memory in the graph.

        Args:
            text: The text content to remember.
            node_type: Type of memory node (fact, event, preference, rule, etc.).
            source: How this memory was obtained (user_stated, agent_inferred, tool_result).
            subject: Optional subject or entity this memory is about.
        """
        content: dict[str, str] = {"text": text}
        if subject:
            content["subject"] = subject
        node = Node(type=node_type, content=content, source=source)
        added = await store.add(node)
        return f"Remembered [{added.type}] id={added.id}: {_shown(added, 80)}"

    @tool(capability="memory")
    async def recall(
        query: str, k: Annotated[int, Range(1, _MAX_RESULTS)] = 5, node_type: str = ""
    ) -> str:
        """Search for relevant memories. A long one shows its start: ``explore_memory`` with its
        id reads it whole.

        Args:
            query: Search text to find related memories.
            k: Maximum number of results to return.
            node_type: Optional filter by node type (empty string for all types).
        """
        type_filter = node_type if node_type else None
        results = await store.search(query, type=type_filter, k=k)
        if not results:
            return "No matching memories found."
        return "\n".join(
            f"[{r.node.type}] id={r.node.id} score={r.score:.2f}: {_shown(r.node, _PREVIEW)}"
            for r in results
        )

    @tool(capability="memory")
    async def explore_memory(node_id: str, depth: Annotated[int, Range(1, _MAX_DEPTH)] = 1) -> str:
        """Read a whole memory node, and the start of its neighbors in the graph.

        Args:
            node_id: The ID of the node to explore.
            depth: How many hops to traverse from the node.
        """
        node = await store.get(node_id)
        if node is None:
            raise _missing(node_id)
        lines = [f"Node [{node.type}] id={node.id}: {_written(node)}"]
        lines.append(f"  source={node.source}, confidence={node.confidence}")
        lines.append(f"  accessed={node.access_count}x")
        neighbors = await store.neighbors(node_id, depth=depth)
        if neighbors:
            lines.append(f"Neighbors ({len(neighbors)}):")
            lines += [f"  [{n.type}] id={n.id}: {_shown(n, _PREVIEW)}" for n in neighbors]
        return "\n".join(lines)

    @tool(capability="memory", risk_level="medium")
    async def forget_memory(node_id: str) -> str:
        """Remove a memory node from the graph.

        Args:
            node_id: The ID of the node to remove.
        """
        if not await store.remove(node_id):
            raise _missing(node_id)
        return f"Removed node {node_id}"

    return ToolGroup(remember, recall, explore_memory, forget_memory)


# The characters of a memory a list shows: a note of a paragraph fits.
_PREVIEW = 500
_MAX_RESULTS = 50
_MAX_DEPTH = 5


def _written(node: Node) -> str:
    """A node's content as text: its texts, then any other value by its name."""
    texts = [value for value in node.content.values() if isinstance(value, str)]
    others = {name: value for name, value in node.content.items() if not isinstance(value, str)}
    return " ".join([*texts, *(f"{name}={json_text(value)}" for name, value in others.items())])


def _shown(node: Node, most: int) -> str:
    """The start of a node's text, and how much of it is left out."""
    text = _written(node)
    if len(text) <= most:
        return text
    return f"{text[:most]}… [{len(text) - most} more characters: explore_memory reads them]"


def _missing(node_id: str) -> ToolFailure:
    return ToolFailure("not_found", f"no memory node {node_id!r}; find one with recall")
