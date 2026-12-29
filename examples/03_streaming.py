"""03 — Streaming.

Stream text chunks from the model. After the stream is consumed,
access the full Response (with usage, cost, etc.) via stream.response.
"""

from __future__ import annotations

from ai_arch_toolkit import LLM

llm = LLM("gpt-4.1-mini")

# --- Sync streaming ---
print("=== stream_sync() ===")
stream = llm.stream_sync("Explain photosynthesis in three sentences.")
for chunk in stream:
    print(chunk, end="", flush=True)

# After the stream is fully consumed, .response is available
if (response := stream.response) is not None:
    usage = response.usage
    print(f"\n\n[Tokens — in: {usage.input_tokens}, out: {usage.output_tokens}]")
    if response.cost is not None:
        print(f"[Cost: ${response.cost:.6f}]")
