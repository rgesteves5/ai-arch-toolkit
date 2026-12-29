"""Guides smoke test: the guides name what the toolkit exports, and link to what exists.

For every page of ``docs/``:

1. A Python block that imports from ``ai_arch_toolkit`` parses, and every name of its
   ``from … import`` lines is there. A block with no such import (a signature, a fragment) is
   not read.
2. Every inline link to another page or to a heading points at one that exists.

Nothing in a guide is run: no LLM is built, no network is touched.
"""

from __future__ import annotations

import ast
import importlib
import re
from pathlib import Path

import pytest

_DOCS = Path(__file__).parent.parent / "docs"
_GUIDES = sorted(_DOCS.glob("*.md"))
_BLOCK = re.compile(r"^( *)```(\w*)[^\n]*\n(.*?)^\1```", re.DOTALL | re.MULTILINE)
_LINK = re.compile(r"\]\((?!https?:|mailto:)([^)#\s]*)#?([^)\s]*)\)")


def _headings(guide: Path) -> set[str]:
    """The anchors of a page, as MkDocs writes them: the second "Cost" is ``cost_1``."""
    prose = _BLOCK.sub("", guide.read_text(encoding="utf-8"))
    anchors: set[str] = set()
    for title in re.findall(r"^#+ (.+)$", prose, re.MULTILINE):
        slug = re.sub(r"[-\s]+", "-", re.sub(r"[^\w\s-]", "", title).strip().lower())
        seen = [slug, *(f"{slug}_{again}" for again in range(1, len(anchors) + 1))]
        anchors.add(next(anchor for anchor in seen if anchor not in anchors))
    return anchors


@pytest.mark.parametrize("guide", _GUIDES, ids=lambda path: path.name)
class TestGuides:
    def test_imports_resolve(self, guide: Path) -> None:
        text = guide.read_text(encoding="utf-8")
        for block in _BLOCK.finditer(text):
            if block[2] != "python" or not re.search(r"^ *(from|import) ai_arch_", block[3], re.M):
                continue
            line = text.count("\n", 0, block.start()) + 1
            try:
                tree = ast.parse(re.sub(f"^{block[1]}", "", block[3], flags=re.MULTILINE))
            except SyntaxError as exc:
                pytest.fail(f"{guide.name}:{line} is not valid Python: {exc}")
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("ai_arch_"):
                    module = importlib.import_module(node.module or "")
                    missing = [a.name for a in node.names if not hasattr(module, a.name)]
                    assert not missing, f"{guide.name}:{line} imports {missing} from {node.module}"

    def test_links_resolve(self, guide: Path) -> None:
        prose = _BLOCK.sub("", guide.read_text(encoding="utf-8"))
        for page, heading in _LINK.findall(prose):
            target = (guide.parent / page).resolve() if page else guide
            assert target.exists(), f"{guide.name} links to {page}, which does not exist"
            if heading and target.suffix == ".md":
                assert heading in _headings(target), f"{guide.name}: no heading {page}#{heading}"


def test_guides_are_found() -> None:
    """Sanity check that the parametrize above isn't silently no-op."""
    assert len(_GUIDES) >= 30, f"Only {len(_GUIDES)} guides found; expected the full set."
