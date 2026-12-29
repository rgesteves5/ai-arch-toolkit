"""Debug: trace a ReAct flow step by step. Calls the Gemini API (GEMINI_API_KEY)."""

from __future__ import annotations

import asyncio

from ai_arch_toolkit.core import LLM, ApprovalDecision
from ai_arch_toolkit.core._state import State
from ai_arch_toolkit.core._tools._group import ToolGroup
from ai_arch_toolkit.toolkit.agents.flows._react import react_flow, react_initial_state
from ai_arch_toolkit.toolkit.tools._python import python_repl

SYSTEM = (
    "You are an expert problem solver with access to a python_repl tool.\n"
    "Use python_repl for ALL computation. Never compute in your head.\n"
    "End with the exact text: The answer is: X"
)


async def run():
    llm = LLM("gemini-3.1-flash-lite", temperature=0.0, max_tokens=4096)
    # python_repl needs approval, and it takes no imports, files or network.
    tools = ToolGroup(python_repl, approval_handler=lambda _: ApprovalDecision.approve())
    flow = react_flow(
        llm,
        tools,
        system=SYSTEM,
        max_iterations=5,
        show_turn_counter=True,
        strip_tools_on_final=True,
    )

    state = State(operational=react_initial_state("What is 17 * 23 + 42 - 15 * 3?"))

    async for event in flow.iter(state):
        if event.type == "step_start":
            print(f"[TRACE]   {event.step_name}: EXECUTING...")
        elif event.type == "step_end" and event.result is not None:
            artifacts = {key: repr(value)[:80] for key, value in event.result.artifacts.items()}
            print(f"[TRACE]   {event.step_name}: DONE, artifacts={artifacts}")
            if event.result.is_error:
                print(f"[TRACE]   {event.step_name}: ERROR={event.result.error!r}")
        elif event.type == "flow_end" and event.trace is not None:
            print(f"[TRACE] Flow ended after {len(event.trace.steps)} step traces")

    response = state.get("response")
    print("\n=== FINAL STATE ===")
    print(f"turn: {state.get('turn')}")
    print(f"needs_llm_call: {state.get('needs_llm_call')}")
    print(f"has_tool_calls: {state.get('has_tool_calls')}")
    msgs = state.get("messages", [])
    print(f"messages: {len(msgs)}")
    for i, m in enumerate(msgs):
        role = m.get("role")
        content = m.get("content", "")
        if isinstance(content, str):
            print(f"  [{i}] {role}: {content[:100]}")
        elif isinstance(content, list):
            parts = []
            for p in content:
                if isinstance(p, dict):
                    if p.get("type") == "tool_use":
                        parts.append(f"tool_use({p['name']})")
                    elif p.get("type") == "tool_result":
                        parts.append(
                            f"tool_result({str(p.get('text', p.get('content', '')))[:50]})"
                        )
                    elif p.get("type") == "text":
                        parts.append(f"text({p.get('text', '')[:50]})")
                    else:
                        parts.append(str(p)[:50])
            print(f"  [{i}] {role}: {', '.join(parts)}")

    if response:
        print(f"\nresponse.text: {response.text!r}")
        print(f"response.tool_calls: {len(response.tool_calls)} calls")
        print(f"response.stop_reason: {response.stop_reason}")


if __name__ == "__main__":
    asyncio.run(run())
