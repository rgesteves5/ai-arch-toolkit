"""``scripts/_example_trace_runner.py``: every LLM call of an example leaves its trace lines."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path
from textwrap import dedent

_ROOT = Path(__file__).parent.parent


def _trace(tmp_path: Path, example: str) -> subprocess.CompletedProcess[str]:
    path = tmp_path / "example.py"
    path.write_text(dedent(example))
    return subprocess.run(
        [sys.executable, str(_ROOT / "scripts" / "_example_trace_runner.py"), str(path)],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": str(_ROOT)},
        timeout=60,
        check=False,
    )


def test_each_call_starts_ends_and_is_counted(tmp_path: Path) -> None:
    ran = _trace(
        tmp_path,
        """
        from ai_arch_toolkit import RequestError, Response
        from tests.fake_provider import fake_llm

        llm, _ = fake_llm(
            Response(text="first answer"), Response(text="second answer"), RequestError("refused")
        )
        llm.complete_sync("one")
        print("".join(llm.stream_sync("two")))
        try:
            llm.complete_sync("three")
        except RequestError:
            print("the example went on")
        """,
    )

    assert ran.returncode == 0, ran.stderr
    out = ran.stdout
    assert out.count("] START call") == 3
    assert out.count("] END  call") == 2
    assert out.count("] FAIL  call") == 1
    assert "first answer\n[TRACE] [CALL 001] RESPONSE_TEXT_END" in out
    assert "error=RequestError: refused" in out
    assert "the example went on" in out
    assert "CALL_SUMMARY total_calls=3 completed_calls=2 failed_calls=1" in out


def test_an_example_that_fails_still_ends_with_its_summary(tmp_path: Path) -> None:
    ran = _trace(tmp_path, "raise ValueError('broken example')")

    assert ran.returncode != 0
    assert "broken example" in ran.stderr
    assert "CALL_SUMMARY total_calls=0 completed_calls=0 failed_calls=0" in ran.stdout


def test_the_help_names_an_example_that_exists() -> None:
    script = (_ROOT / "scripts" / "run_examples.py").read_text()
    named = re.findall(r"examples/\d\d_\w+\.py", script)
    assert named
    assert not [path for path in named if not (_ROOT / path).is_file()]
