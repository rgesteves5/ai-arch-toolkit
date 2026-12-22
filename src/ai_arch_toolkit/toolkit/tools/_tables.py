"""A table as lines a model reads: one per row, its cells joined by `` | `` (D40).

A cell that spans rows repeats on each of them, so every row reads whole, and one that spans
columns leaves the others empty. The HTML a wiki renders (``_wiki_html``) and the narrative of a
drug label (``_spl``, CDA's ``rowspan`` and ``colspan``) are laid out the same way. What spans add
to a page is bounded by one budget of characters (``SpanBudget``), shared by its tables, those
inside a cell included: hostile markup cannot multiply the text it reads as.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

# A span larger than this is the markup's mistake, not a table's shape.
_MAX_ROWSPAN = 500
_MAX_COLSPAN = 50
# The characters a page's spans may add to its text: many times what a real page's do.
_MAX_SPAN_CHARS = 500_000
_SEPARATOR = " | "


@dataclass(slots=True)
class Cell:
    """A table cell: its values, and the rows and columns it spans."""

    parts: list[str] = field(default_factory=list)
    rowspan: int = 1
    colspan: int = 1

    def text(self) -> str:
        return "; ".join(part for part in self.parts if part)


def cell(rowspan: str | None, colspan: str | None, *parts: str) -> Cell:
    """A cell with the spans its ``rowspan`` and ``colspan`` attributes give, within the caps (a
    value that is no positive integer spans one)."""
    return Cell(
        parts=list(parts),
        rowspan=_span(rowspan, _MAX_ROWSPAN),
        colspan=_span(colspan, _MAX_COLSPAN),
    )


@dataclass(slots=True)
class SpanBudget:
    """The characters the spans of one page may still add to its text; every table of the page
    spends from it, so a table inside a repeated cell cannot start a budget of its own."""

    left: int = _MAX_SPAN_CHARS

    def spend(self, text: str = "") -> bool:
        """Pay for one more cell holding ``text``; ``False``, and nothing spent, when it is more
        than what is left."""
        cost = len(_SEPARATOR) + len(text)
        if cost > self.left:
            return False
        self.left -= cost
        return True


def table_lines(
    rows: Sequence[Sequence[Cell]], caption: str = "", *, spans: SpanBudget
) -> list[str]:
    """``Table: caption``, then one line per row with every span laid out; a row's empty cells at
    its end are left out, and a row with nothing in it."""
    lines = []
    for row in grid(rows, spans):
        while row and not row[-1]:
            row.pop()
        if row:
            lines.append(_SEPARATOR.join(row))
    return ([f"Table: {caption}"] if caption else []) + lines


def grid(rows: Sequence[Sequence[Cell]], spans: SpanBudget) -> list[list[str]]:
    """The rows with every span laid out: a row-spanning cell repeats below, a column-spanning
    one leaves its other columns empty.

    Each cell this adds is paid from ``spans``. A text longer than what is left is not repeated
    (its column stays, empty), and once nothing is left each row keeps its own cells alone.
    """
    laid_out: list[list[str]] = []
    below: dict[int, tuple[str, int]] = {}  # column -> (text, rows still to fill)
    for row in rows:
        out: list[str] = []
        far = max(below, default=-1)  # the last column a span from above fills in this row
        cells = iter(row)
        current = next(cells, None)
        while current is not None or len(out) <= far:
            column = len(out)
            if column in below or current is None:  # a span from above, or a gap before one
                text, left = below.pop(column, ("", 0))
                if not spans.spend(text):
                    text = ""
                    if not spans.spend():
                        below.clear()
                        far = -1
                        continue
                out.append(text)
                if left > 1:
                    below[column] = (text, left - 1)
                continue
            text = current.text()
            width = 1
            while width < current.colspan and spans.spend():
                width += 1
            out += [text, *[""] * (width - 1)]
            if current.rowspan > 1:
                below |= {
                    column + offset: (text if offset == 0 else "", current.rowspan - 1)
                    for offset in range(width)
                }
            current = next(cells, None)
        laid_out.append(out)
    return laid_out


def _span(value: str | None, ceiling: int) -> int:
    try:
        number = int(value or "")
    except ValueError:
        number = 1
    return min(max(number, 1), ceiling)
