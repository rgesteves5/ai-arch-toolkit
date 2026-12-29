"""How to install an optional extra, in the words of every error that asks for one."""

from __future__ import annotations

# The package is not on PyPI, so its name alone installs nothing: this is the one place to change
# when it is.
_SOURCE = "git+https://github.com/rgesteves5/ai-arch-toolkit.git"


def install_command(extra: str) -> str:
    """The command that installs the package with its optional ``extra``."""
    return f'pip install "ai-arch-toolkit[{extra}] @ {_SOURCE}"'
