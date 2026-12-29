"""21 — Stream Fallback.

When a primary provider fails during streaming, the LLM automatically
falls back to a secondary provider. This works for both stream() and
stream_events().

Requires API keys for both providers (e.g. ANTHROPIC_API_KEY + OPENAI_API_KEY).
"""

from __future__ import annotations

from ai_arch_toolkit import LLM

# Primary: Anthropic, Fallback: OpenAI
llm = LLM("claude-sonnet-5", fallback="gpt-4.1-mini")

print("=== Streaming with fallback ===\n")

# If Anthropic fails, OpenAI takes over transparently
stream = llm.stream_sync("What are the three laws of thermodynamics?")
for chunk in stream:
    print(chunk, end="", flush=True)

if (response := stream.response) is not None:
    usage = response.usage
    print(f"\n\n[Model used: {response.model}]")
    print(f"[Tokens — in: {usage.input_tokens}, out: {usage.output_tokens}]")
    if response.cost is not None:
        print(f"[Cost: ${response.cost:.6f}]")
