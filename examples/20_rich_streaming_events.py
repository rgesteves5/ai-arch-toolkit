"""20 — Rich Streaming Events.

stream_events() yields structured StreamEvent objects instead of plain
text chunks. Each event has a kind: "text", "thinking", "tool_call_delta" (a piece of a tool
call while the model writes it), "tool_call" (the finished call), or "image".

This is useful for building UIs that render different event types
differently (e.g. collapsible thinking blocks, formatted tool calls).
"""

from __future__ import annotations

from ai_arch_toolkit import LLM

llm = LLM("gpt-4.1-mini")

print("=== Rich streaming events ===\n")

stream = llm.stream_events_sync("Explain why the sky is blue in two sentences.")

writing: set[int] = set()  # the tool calls whose pieces have started
for event in stream:
    if event.kind == "text":
        print(event.text, end="", flush=True)
    elif event.thinking is not None:
        print(f"\n[thinking] {event.thinking.text[:80]}...")
    elif (piece := event.tool_call_delta) is not None:
        if piece.index not in writing:
            writing.add(piece.index)
            print(f"\n[writing {piece.name}] ", end="")
        print(piece.input_json, end="", flush=True)
    elif event.tool_call is not None:
        print(f"\n[tool_call] {event.tool_call.name}({event.tool_call.input})")

if (response := stream.response) is not None:
    usage = response.usage
    print(f"\n\n[Tokens — in: {usage.input_tokens}, out: {usage.output_tokens}]")
    if response.cost is not None:
        print(f"[Cost: ${response.cost:.6f}]")
