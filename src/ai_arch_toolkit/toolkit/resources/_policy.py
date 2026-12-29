"""Security and size policies for resource loading."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ai_arch_toolkit.toolkit.resources._errors import (
    ResourcePolicyError,
    ResourceTooLargeError,
)


@dataclass(frozen=True, slots=True, kw_only=True)
class ResourcePolicy:
    """Restrictions applied before a resource is read or decoded.

    ``allowed_roots`` bounds the files on disk, and ``allowed_packages`` the installed packages
    whose files a ``package://`` reference may read: ``None`` for any, an empty set for none. A
    package's own name covers those inside it. ``allow_symlinks=False`` refuses a path with a link
    in it, a linked folder on the way included, unless the link is at the top of the file system
    (``/tmp`` on macOS) or on the way to an allowed root.
    """

    allowed_roots: tuple[Path, ...] = ()
    allowed_packages: frozenset[str] | None = None
    max_bytes: int = 5 * 1024 * 1024
    allow_remote: bool = False
    allow_symlinks: bool = True
    allow_absolute_paths: bool = True
    allowed_media_types: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        roots = tuple(Path(root).expanduser().resolve() for root in self.allowed_roots)
        object.__setattr__(self, "allowed_roots", roots)
        if (
            not isinstance(self.max_bytes, int)
            or isinstance(self.max_bytes, bool)
            or self.max_bytes <= 0
        ):
            raise ValueError("ResourcePolicy.max_bytes must be a positive integer")
        if not isinstance(self.allow_remote, bool):
            raise TypeError("ResourcePolicy.allow_remote must be a boolean")
        if not isinstance(self.allow_symlinks, bool):
            raise TypeError("ResourcePolicy.allow_symlinks must be a boolean")
        if not isinstance(self.allow_absolute_paths, bool):
            raise TypeError("ResourcePolicy.allow_absolute_paths must be a boolean")
        if self.allowed_packages is not None:
            if isinstance(self.allowed_packages, str):
                raise TypeError("ResourcePolicy.allowed_packages must be a set of names, not text")
            packages = frozenset(self.allowed_packages)
            if not all(isinstance(package, str) and package for package in packages):
                raise ValueError("ResourcePolicy.allowed_packages must contain non-empty strings")
            object.__setattr__(self, "allowed_packages", packages)
        media_types = frozenset(self.allowed_media_types)
        if not all(isinstance(media_type, str) and media_type for media_type in media_types):
            raise ValueError("ResourcePolicy.allowed_media_types must contain non-empty strings")
        object.__setattr__(self, "allowed_media_types", media_types)

    def check_path(self, path: Path) -> Path:
        """Validate and return the canonical path."""
        expanded = path.expanduser()
        if not self.allow_absolute_paths and expanded.is_absolute():
            raise ResourcePolicyError(f"absolute resource paths are not allowed: {expanded}")
        if not self.allow_symlinks and (link := self._link_in(expanded)) is not None:
            raise ResourcePolicyError(f"symbolic links are not allowed: {link}")
        resolved = expanded.resolve()
        if self.allowed_roots and not any(
            resolved == root or resolved.is_relative_to(root) for root in self.allowed_roots
        ):
            roots = ", ".join(str(root) for root in self.allowed_roots)
            raise ResourcePolicyError(
                f"resource path {resolved} is outside allowed roots: {roots}"
            )
        return resolved

    def _link_in(self, path: Path) -> Path | None:
        """The first link in ``path`` as it is written, its folders included.

        Two kinds of linked folder are followed: one at the top of the file system, which the
        system made (``/tmp`` on macOS), and one on the way to an allowed root.
        """
        for place in reversed((path, *path.parents)):
            if not place.is_symlink():
                continue
            of_the_system = place.is_absolute() and place.parent == Path(place.anchor)
            leads_to, stands_in = place.resolve(), place.parent.resolve()
            to_a_root = any(
                root.is_relative_to(leads_to) and not stands_in.is_relative_to(root)
                for root in self.allowed_roots
            )
            if place == path or not (of_the_system or to_a_root):
                return place
        return None

    def check_package(self, package: str) -> None:
        """Reject a package outside an optional allowlist."""
        if self.allowed_packages is None or any(
            package == allowed or package.startswith(f"{allowed}.")
            for allowed in self.allowed_packages
        ):
            return
        choices = ", ".join(sorted(self.allowed_packages)) or "(none)"
        raise ResourcePolicyError(
            f"resources of the package {package!r} are not allowed; allowed: {choices}"
        )

    def check_size(self, size: int, *, uri: str) -> None:
        """Reject resources larger than the configured limit."""
        if size > self.max_bytes:
            raise ResourceTooLargeError(
                f"resource {uri!r} is {size} bytes; maximum is {self.max_bytes} bytes"
            )

    def check_media_type(self, media_type: str, *, uri: str) -> None:
        """Reject media types outside an optional allowlist."""
        if self.allowed_media_types and media_type not in self.allowed_media_types:
            allowed = ", ".join(sorted(self.allowed_media_types))
            raise ResourcePolicyError(
                f"resource {uri!r} has media type {media_type!r}; allowed: {allowed}"
            )


__all__ = ["ResourcePolicy"]
