"""Resource origin loaders."""

from __future__ import annotations

import importlib.resources
import importlib.util
import sys
from collections import deque
from collections.abc import Sequence
from importlib.machinery import ModuleSpec
from importlib.resources.abc import Traversable
from pathlib import Path
from typing import Protocol
from urllib.parse import unquote, urlparse

from ai_arch_toolkit.toolkit.resources._errors import ResourceError, ResourceLoadError
from ai_arch_toolkit.toolkit.resources._policy import ResourcePolicy
from ai_arch_toolkit.toolkit.resources._types import ResourceRef


class ResourceLoader(Protocol):
    """Load bytes for a resource reference."""

    name: str

    def load(self, ref: ResourceRef, policy: ResourcePolicy) -> tuple[bytes, str]:
        """Return resource bytes and a canonical URI."""
        ...


class FileResourceLoader:
    """Load local filesystem resources."""

    name = "file"

    def load(self, ref: ResourceRef, policy: ResourcePolicy) -> tuple[bytes, str]:
        parsed = urlparse(ref.uri)
        raw_path = unquote(parsed.path) if parsed.scheme == "file" else ref.uri
        path = policy.check_path(Path(raw_path))
        try:
            size = path.stat().st_size
            policy.check_size(size, uri=ref.uri)
            raw = path.read_bytes()
        except ResourceError:
            raise
        except OSError as exc:
            raise ResourceLoadError(f"could not read resource {ref.uri!r}: {exc}") from exc
        policy.check_size(len(raw), uri=ref.uri)
        return raw, str(path)


def package_files(package: str) -> Traversable:
    """The files of an installed package, or those beside a module, found without importing it:
    reading one of its data files runs none of its code.

    Raises:
        ModuleNotFoundError: No package or module of that name is installed.
    """
    if (loaded := sys.modules.get(package)) is not None:
        return importlib.resources.files(loaded)
    parts = deque(package.split("."))
    path: Sequence[str] | None = None
    found: ModuleSpec | None = None
    while parts:
        if found is not None and path is None:  # a module holds no package
            raise ModuleNotFoundError(f"{found.name!r} is not a package", name=found.name)
        spec = _spec(f"{found.name}.{parts[0]}" if found else parts[0], path)
        if spec is None:
            break
        found, path = spec, spec.submodule_search_locations
        parts.popleft()
    if found is None:
        raise ModuleNotFoundError(f"no package named {package!r}", name=package)
    files = importlib.resources.files(importlib.util.module_from_spec(found))
    # The rest are folders of that package without an ``__init__.py``, or a module in one.
    while parts:
        part = parts.popleft()
        if (folder := files.joinpath(part)).is_dir():
            files = folder
        elif parts or not files.joinpath(f"{part}.py").is_file():
            raise ModuleNotFoundError(f"no package named {package!r}", name=package)
    return files


def _spec(name: str, path: Sequence[str] | None) -> ModuleSpec | None:
    """What the import system finds, or ``None``: it cannot say of a folder without
    ``__init__.py`` in a package not imported yet, whose module it asks for (a ``KeyError``, and
    from Python 3.15 on a ``ModuleNotFoundError`` that names the package)."""
    try:
        found = (finder.find_spec(name, path) for finder in sys.meta_path)
        return next((each for each in found if each is not None), None)
    except KeyError:
        return None
    except ModuleNotFoundError as exc:
        if exc.name != name.rpartition(".")[0]:  # a finder that lacks a module of its own
            raise
        return None


class PackageResourceLoader:
    """Load ``package://module/path`` resources from an installed package, without importing it."""

    name = "package"

    def load(self, ref: ResourceRef, policy: ResourcePolicy) -> tuple[bytes, str]:
        parsed = urlparse(ref.uri)
        package = parsed.netloc
        resource_path = unquote(parsed.path.lstrip("/"))
        if not package or not resource_path:
            raise ResourceLoadError("package resources must use package://module/path syntax")
        if any(part in {"", ".", ".."} for part in resource_path.split("/")):
            raise ResourceLoadError("package resource paths cannot contain '.' or '..' segments")
        policy.check_package(package)
        try:
            target = package_files(package).joinpath(resource_path)
            raw = target.read_bytes()
        except (ImportError, FileNotFoundError, ModuleNotFoundError, OSError) as exc:
            raise ResourceLoadError(f"could not read package resource {ref.uri!r}: {exc}") from exc
        policy.check_size(len(raw), uri=ref.uri)
        return raw, ref.uri


__all__ = ["FileResourceLoader", "PackageResourceLoader", "ResourceLoader"]
