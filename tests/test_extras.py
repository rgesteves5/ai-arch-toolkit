"""The command an error gives for an optional extra (the package is not on PyPI)."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import pytest

from ai_arch_toolkit.core._extras import install_command
from ai_arch_toolkit.core._providers._imports import require_sdk

_ROOT = Path(__file__).parents[1]


def test_the_command_names_where_the_package_is() -> None:
    assert install_command("yaml") == (
        'pip install "ai-arch-toolkit[yaml] @ '
        'git+https://github.com/rgesteves5/ai-arch-toolkit.git"'
    )


def test_a_missing_sdk_says_how_to_install_it() -> None:
    with pytest.raises(ImportError) as caught, require_sdk("openai"):
        raise ImportError("no module")

    assert install_command("openai") in str(caught.value)


def test_no_module_writes_a_command_of_its_own() -> None:
    written = [
        str(path.relative_to(_ROOT))
        for path in (_ROOT / "src" / "ai_arch_toolkit").rglob("*.py")
        if "ai-arch-toolkit[" in path.read_text(encoding="utf-8") and path.name != "_extras.py"
    ]

    assert written == []


def test_every_extra_an_error_names_exists() -> None:
    project = tomllib.loads((_ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    named = {
        extra
        for path in (_ROOT / "src" / "ai_arch_toolkit").rglob("*.py")
        for extra in re.findall(
            r"(?:install_command|require_sdk)\([\"'](\w+)[\"']\)", path.read_text(encoding="utf-8")
        )
    }

    assert named and named <= set(project["optional-dependencies"])
