"""Shared test fixtures."""

from __future__ import annotations

import socket
from collections.abc import Callable, Iterator
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from ai_arch_toolkit.core import _pricing
from ai_arch_toolkit.core._middleware import Request
from ai_arch_toolkit.core._providers._base import Prepared
from ai_arch_toolkit.toolkit.tools import _http
from tests.wire_contract import ADAPTERS, WireLog


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "wire_contract(tolerate): regexes of the SDK-contract violations a test sends on purpose",
    )


def _checked(
    adapter: type[Any], log: WireLog, method: str = "prepare"
) -> Callable[[Any, Request], Prepared[Any]]:
    prepare = getattr(adapter, method)
    name = adapter.__name__

    def checked(self: Any, request: Request) -> Prepared[Any]:
        prepared = prepare(self, request)
        log.record(name, prepared.params)
        return prepared

    return checked


# The day prices are read for, fixed: a price may end on a date (D50), and the tests that assert
# the table's promotional prices must not change verdict when a promotion ends. A test of the
# switch patches ``_pricing._today`` itself.
PRICE_DAY = date(2026, 10, 4)


@pytest.fixture(autouse=True)
def price_day(monkeypatch: pytest.MonkeyPatch) -> date:
    monkeypatch.setattr(_pricing, "_today", lambda: PRICE_DAY)
    return PRICE_DAY


@pytest.fixture(autouse=True)
def wire_log(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> Iterator[WireLog]:
    """Every request an adapter prepares in a test, checked against its SDK's own contract
    (``tests/wire_contract.py``, R02 step 4). A violation fails the test, unless the test sends it
    on purpose and says so with ``@pytest.mark.wire_contract(tolerate=[regex, ...])``."""
    log = WireLog()
    for adapter in ADAPTERS:
        monkeypatch.setattr(adapter, "prepare", _checked(adapter, log))
        # Image generations too (D46); an adapter without image models refuses before.
        monkeypatch.setattr(adapter, "prepare_image", _checked(adapter, log, "prepare_image"))
    yield log
    marker = request.node.get_closest_marker("wire_contract")
    if found := log.unexpected(marker.kwargs["tolerate"] if marker else ()):
        pytest.fail("requests outside the SDK's contract:\n  " + "\n  ".join(found), pytrace=False)


# --- Toolkit tool tests run offline ---------------------------------------------------------
#
# They simulate the network at the tools' one seam, ``_http._open`` (see ``tests/toolkit/
# http_fakes.py``); a test that forgets to meets a blocked socket, and the tool raises its
# failure instead of making a real call. These fixtures live here and not in a
# ``tests/toolkit/conftest.py``: pytest 9.1 drops a directory conftest's fixtures when a command
# line interleaves that directory's files with other directories' (measured in R03).

_TOOLKIT_TESTS = Path(__file__).resolve().parent / "toolkit"


def _refuse(*_args: object, **_kwargs: object) -> None:
    msg = "network access is blocked in toolkit tests"
    raise OSError(msg)


@pytest.fixture(autouse=True)
def _toolkit_sockets_blocked(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    if request.path.is_relative_to(_TOOLKIT_TESTS):
        monkeypatch.setattr(socket.socket, "connect", _refuse)
        monkeypatch.setattr(socket.socket, "connect_ex", _refuse)
        monkeypatch.setattr(socket, "create_connection", _refuse)
        monkeypatch.setattr(socket, "getaddrinfo", _refuse)


@pytest.fixture(autouse=True)
def throttle_waits(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """The tools' throttle waits, in seconds, recorded instead of slept (in toolkit tests)."""
    waits: list[float] = []
    if request.path.is_relative_to(_TOOLKIT_TESTS):
        monkeypatch.setattr(_http, "_THROTTLE", _http._Throttle(sleep=waits.append))
    return waits


@pytest.fixture
def sandbox(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A small working directory for the tools, three levels deep, so "../.." stays inside
    ``tmp_path`` (the toolkit's invariants and contract)."""
    cwd = tmp_path / "a" / "b" / "c"
    cwd.mkdir(parents=True)
    (cwd / "notes.txt").write_text("needle in a file\n")
    (cwd / "data.csv").write_text("a,b\n1,2\n")
    monkeypatch.chdir(cwd)
    return cwd
