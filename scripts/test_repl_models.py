"""Mini test: verify python_repl works with Gemini Flash Lite and Claude Haiku.

Runs a simple BBEH-style problem through react_flow with python_repl to check
that tool results are actually visible to the model (not "None").

Usage:
    set -a && source .env && set +a
    uv run python scripts/test_repl_models.py
"""

from __future__ import annotations

import asyncio
import json
import logging
import traceback

from ai_arch_toolkit.core import LLM, ApprovalDecision
from ai_arch_toolkit.core._state import State
from ai_arch_toolkit.core._tools._group import ToolGroup
from ai_arch_toolkit.toolkit.agents.flows._react import react_flow, react_initial_state
from ai_arch_toolkit.toolkit.tools._python import python_repl

logging.basicConfig(level=logging.DEBUG, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

SYSTEM = (
    "You are an expert problem solver with access to a python_repl tool.\n"
    "Use python_repl for ALL computation. Never compute in your head.\n"
    "End with 'The answer is: X' (not in a tool call)."
)

# Simple problems where the model MUST use python_repl to get the right answer
PROBLEMS = [
    {
        "question": "What is sorted(['banana', 'apple', 'cherry'])? Give the sorted list.",
        "expected": "apple",  # substring check
    },
    {
        "question": (
            "Alice, Bob, and Claire are playing a game. Alice has a ball, Bob has a hat, "
            "Claire has a shoe. Alice and Bob swap items. What does Bob have now?"
        ),
        "expected": "ball",
    },
    {
        "question": "What is 17 * 23 + 42 - 15 * 3?",
        "expected": "388",  # 391 + 42 - 45 = 388
    },
]

MODELS = [
    ("gemini-3.1-flash-lite", 0.0),
    # ("claude-haiku-4-5-20251001", 0.0),  # billing blocked
]


async def test_model(model_name: str, temperature: float) -> int:
    """Ask every problem and return how many were not answered right."""
    print(f"\n{'=' * 60}")
    print(f"MODEL: {model_name}")
    print(f"{'=' * 60}")

    llm = LLM(model_name, temperature=temperature, max_tokens=4096)
    # python_repl needs approval, and it takes no imports, files or network.
    tools = ToolGroup(python_repl, approval_handler=lambda _: ApprovalDecision.approve())
    flow = react_flow(
        llm,
        tools,
        system=SYSTEM,
        max_iterations=5,
    )

    failed = 0
    for i, problem in enumerate(PROBLEMS, 1):
        print(f"\n--- Problem {i}: {problem['question'][:60]}...")
        state = State(operational=react_initial_state(problem["question"]))
        try:
            result = await flow.run(state)
            response = state.get("response")
            answer = response.text if response else "(no response)"
            for msg in state.get("messages", []):
                if msg["role"] == "assistant":
                    if msg["content"]:
                        print(f"  ASSISTANT: {msg['content'][:120]}")
                    for call in msg.get("tool_calls", ()):
                        print(f"  TOOL CALL: {call['name']}({json.dumps(call['input'])[:100]})")
                elif msg["role"] == "tool":
                    print(f"  TOOL RESULT: {str(msg['content'])[:120]}")

            # Check answer
            has_expected = problem["expected"].lower() in answer.lower()
            failed += not has_expected
            status = "PASS" if has_expected else "FAIL"
            print(f"  ANSWER: {answer[:200]}")
            print(f"  STATUS: {status} (expected '{problem['expected']}' in answer)")
            print(f"  COST: ${result.total_cost:.4f}")
        except Exception as e:
            failed += 1
            print(f"  ERROR: {e}")
            traceback.print_exc()
    return failed


async def main() -> int:
    # First verify python_repl works locally
    print("Local python_repl sanity check:")
    print(f"  python_repl('2+2') = {python_repl('2+2')!r}")
    print(f"  python_repl('x=5\\nprint(x)') = {python_repl('x=5\nprint(x)')!r}")
    print(f"  python_repl('sorted([3,1,2])') = {python_repl('sorted([3,1,2])')!r}")

    failed = 0
    for model_name, temp in MODELS:
        try:
            failed += await test_model(model_name, temp)
        except Exception as e:
            failed += 1
            print(f"\nFATAL ERROR with {model_name}: {e}")
            traceback.print_exc()
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
