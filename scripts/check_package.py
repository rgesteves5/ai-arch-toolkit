"""Check the built package as a user installs it: no extra, no repository around it.

Run it with the wheel alone in the environment, from outside the repository's ``src``:

    uv build --wheel
    uv run --isolated --no-project --with dist/*.whl python scripts/check_package.py

It imports every module, or meets the error that names the extra to install, reads the data files
the code needs, and answers a tool call.
"""

from __future__ import annotations

import importlib
import pkgutil
import sys
from pathlib import Path

import ai_arch_toolkit
from ai_arch_toolkit import ToolCall, ToolGroup, model_catalog, pricing
from ai_arch_toolkit._cli import build_parser
from ai_arch_toolkit.toolkit.tools import math_eval

# The two demos that import their framework at once: Inspect AI (the ``bench`` extra) and Reflex
# (the ``app`` extra). The others are checked with the package.
SKIPPED = ("ai_arch_toolkit.nanope.bbeh", "ai_arch_toolkit.nanope.research_center.app")


def _modules() -> list[str]:
    found = pkgutil.walk_packages(
        ai_arch_toolkit.__path__, "ai_arch_toolkit.", onerror=lambda name: None
    )
    return [m.name for m in found if not m.name.startswith(SKIPPED)]


def main() -> int:
    where = Path(ai_arch_toolkit.__file__).parent
    problems: list[str] = []
    if "site-packages" not in where.parts:
        problems.append(f"this is not the installed package: {where}")
    if not (where / "py.typed").is_file():
        problems.append("py.typed is missing")
    names = _modules()
    for name in names:
        if name.endswith("__main__"):
            continue
        try:
            importlib.import_module(name)
        except ImportError as exc:
            if "ai-arch-toolkit[" not in str(exc):  # else it says which extra it needs
                problems.append(f"{name} does not import: {exc}")
        except Exception as exc:
            problems.append(f"{name} does not import: {type(exc).__name__}: {exc}")
    if not pricing.list_models() or not model_catalog.entries():
        problems.append("the price table or the model catalog is missing")
    call = ToolCall(id="1", name="math_eval", input={"expression": "6 * 7"})
    if (answer := ToolGroup(math_eval).execute(call).to_model_text()) != "42":
        problems.append(f"math_eval answered {answer!r}")
    build_parser()
    for problem in problems:
        print(f"error: {problem}", file=sys.stderr)
    print(f"{len(names)} modules checked in {where}, {len(problems)} problems")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
