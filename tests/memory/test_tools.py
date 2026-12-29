"""Tests for memory tools."""

from __future__ import annotations

from ai_arch_toolkit.toolkit.memory._tools import memory_tools
from ai_arch_toolkit.toolkit.memory.graph import NetworkXBackend
from ai_arch_toolkit.toolkit.memory.graph._store import GraphStore
from tests.memory.conftest import make_node


class TestMemoryTools:
    async def test_remember_and_recall(self):
        store = GraphStore(NetworkXBackend())
        tools = memory_tools(store)
        # Remember
        result = (
            await tools.async_execute(
                _make_tool_call("remember", {"text": "Python is great", "node_type": "fact"})
            )
        ).to_model_text()
        assert "Remembered" in result
        # Recall
        result = (
            await tools.async_execute(_make_tool_call("recall", {"query": "Python"}))
        ).to_model_text()
        assert "Python is great" in result

    async def test_recall_no_results(self):
        store = GraphStore(NetworkXBackend())
        tools = memory_tools(store)
        result = (
            await tools.async_execute(_make_tool_call("recall", {"query": "nonexistent"}))
        ).to_model_text()
        assert "No matching memories" in result

    async def test_explore(self):
        store = GraphStore(NetworkXBackend())
        await store.add(make_node(id="n1", content={"text": "main node"}))
        await store.add(make_node(id="n2", content={"text": "neighbor"}))
        await store.connect("n1", "n2", "RELATED")
        tools = memory_tools(store)
        result = (
            await tools.async_execute(_make_tool_call("explore_memory", {"node_id": "n1"}))
        ).to_model_text()
        assert "main node" in result
        assert "neighbor" in result

    async def test_forget(self):
        store = GraphStore(NetworkXBackend())
        await store.add(make_node(id="n1", content={"text": "forget me"}))
        tools = memory_tools(store)
        result = (
            await tools.async_execute(_make_tool_call("forget_memory", {"node_id": "n1"}))
        ).to_model_text()
        assert "Removed" in result
        assert await store.backend.get_node("n1") is None


def _make_tool_call(name: str, input: dict) -> object:
    """Create a minimal ToolCall-like object."""
    from ai_arch_toolkit.core._response import ToolCall

    return ToolCall(id=f"call_{name}", name=name, input=input)


class TestMissingNodes:
    """A node that does not exist is a typed failure, not a string (T01)."""

    async def test_exploring_or_forgetting_a_missing_node_is_not_found(self):
        tools = memory_tools(GraphStore(NetworkXBackend()))
        for name in ("explore_memory", "forget_memory"):
            result = await tools.async_execute(_make_tool_call(name, {"node_id": "nope"}))

            assert not result.ok and result.error is not None
            assert result.error.type == "not_found"
            assert "nope" in result.error.message and "recall" in result.error.message


class TestWholeMemories:
    """What a list leaves out is said, and one tool reads it."""

    NOTE = "Who to call when the build fails: " + "x" * 600 + " Marta, extension 4471"

    async def test_a_note_of_a_paragraph_is_shown_whole(self):
        store = GraphStore(NetworkXBackend())
        text = "The person to call when the nightly build of the billing service fails " * 3
        await store.add(make_node(id="n1", content={"text": text}))

        shown = await memory_tools(store).async_execute(
            _make_tool_call("recall", {"query": "nightly"})
        )

        assert text in shown.to_model_text()

    async def test_a_longer_one_says_what_is_missing_and_how_to_read_it(self):
        store = GraphStore(NetworkXBackend())
        await store.add(make_node(id="n1", content={"text": self.NOTE, "level": 3}))
        await store.add(make_node(id="n2", content={"text": "neighbor"}))
        await store.connect("n1", "n2", "NEXT")
        await store.connect("n2", "n1", "NEXT")
        tools = memory_tools(store)

        async def run(name: str, **arguments: object) -> str:
            return (await tools.async_execute(_make_tool_call(name, arguments))).to_model_text()

        listed = await run("recall", query="build")
        left = len(self.NOTE) + len(" level=3") - 500
        assert "4471" not in listed and f"[{left} more characters: explore_memory" in listed
        assert f"[{left} more characters" in await run("explore_memory", node_id="n2")
        whole = await run("explore_memory", node_id="n1")
        assert self.NOTE in whole and "level=3" in whole

    async def test_a_bound_outside_its_range_is_refused(self):
        tools = memory_tools(GraphStore(NetworkXBackend()))
        for name, arguments in (
            ("recall", {"query": "x", "k": 0}),
            ("recall", {"query": "x", "k": 10_000}),
            ("explore_memory", {"node_id": "x", "depth": 99}),
        ):
            result = await tools.async_execute(_make_tool_call(name, arguments))
            assert result.error is not None and result.error.type == "validation_error"

    def test_the_tools_that_write_say_so_to_a_gate(self):
        policies = {
            tool.__name__: tool.__tool_definition__.policy
            for tool in memory_tools(GraphStore(NetworkXBackend())).tools
        }

        assert {policy.capability for policy in policies.values()} == {"memory"}
        risks = {name: policy.risk_level for name, policy in policies.items()}
        assert risks == {
            "remember": "medium",
            "recall": "low",
            "explore_memory": "low",
            "forget_memory": "medium",
        }
