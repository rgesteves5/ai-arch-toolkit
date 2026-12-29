"""Shared persistence helpers."""

from __future__ import annotations

import contextlib
import json
import os
import stat
import tempfile
from datetime import date, time
from pathlib import Path
from typing import Any


def _json_value(value: Any) -> str:
    if isinstance(value, date | time):  # a datetime is a date
        return value.isoformat()
    raise ValueError(
        f"cannot save a {type(value).__name__} ({str(value)[:80]!r}) as JSON; store text, "
        "numbers, booleans, dates, lists and dictionaries"
    )


def atomic_write_json(path: str | Path, data: dict[str, Any]) -> None:
    """Atomically write JSON to ``path`` using a same-directory temp file.

    A link at ``path`` keeps pointing where it does: the file it names is written. A file that is
    replaced keeps its permissions; a new one is its owner's alone to read. A date is written as
    its ISO text, which is what a load gives back.

    Raises:
        ValueError: ``data`` holds a value JSON has no form for; ``path`` stays as it was.
    """
    target = Path(os.path.realpath(path))
    target.parent.mkdir(parents=True, exist_ok=True)

    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.name}.",
        suffix=".tmp",
        dir=target.parent,
        text=True,
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, default=_json_value)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        with contextlib.suppress(FileNotFoundError):
            tmp_path.chmod(stat.S_IMODE(target.stat().st_mode))
        os.replace(tmp_path, target)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def load_json_object(path: str | Path) -> dict[str, Any]:
    """Load a JSON object from disk with a clear top-level shape error."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {path!s}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("Persistence payload must be a JSON object")
    return data
