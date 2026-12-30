"""Resource resolver, codec, policy, and provenance tests."""

from __future__ import annotations

import hashlib
import importlib
import json
import sys
import zipfile
from pathlib import Path
from unittest.mock import patch

import pytest

from ai_arch_toolkit.toolkit.resources import (
    Resource,
    ResourceDecodeError,
    ResourceLoadError,
    ResourcePolicy,
    ResourcePolicyError,
    ResourceRef,
    ResourceResolver,
    ResourceTooLargeError,
    load_resource,
    load_resources,
)


def test_resource_from_text_preserves_raw_text_and_fingerprint() -> None:
    resource = Resource.from_text("Olá 🌍", uri="memory://greeting")

    assert resource.raw == "Olá 🌍".encode()
    assert resource.text == "Olá 🌍"
    assert resource.data == "Olá 🌍"
    assert resource.fingerprint == "sha256:" + hashlib.sha256(resource.raw).hexdigest()
    assert resource.provenance is not None
    assert resource.provenance.loader == "memory"


def test_resource_from_bytes_preserves_binary_memory_content() -> None:
    resource = Resource.from_bytes(b"\x00\x01", uri="memory://fixture")
    assert resource.data == b"\x00\x01"
    assert resource.text is None
    assert resource.provenance is not None
    assert resource.provenance.loader == "memory"
    with pytest.raises(TypeError, match="raw must be bytes"):
        Resource.from_bytes("bad")  # type: ignore[arg-type]


def test_resource_metadata_is_copied_and_read_only() -> None:
    metadata = {"kind": "prompt"}
    resource = Resource.from_text("text", metadata=metadata)
    metadata["kind"] = "changed"

    assert resource.metadata["kind"] == "prompt"
    with pytest.raises(TypeError):
        resource.metadata["kind"] = "blocked"  # type: ignore[index]


def test_resource_ref_validation() -> None:
    with pytest.raises(ValueError, match="uri is required"):
        ResourceRef(uri="")
    with pytest.raises(TypeError, match="media_type"):
        ResourceRef(uri="x", media_type=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="encoding"):
        ResourceRef(uri="x", encoding="")


def test_resource_value_validation() -> None:
    ref = ResourceRef(uri="memory://value")
    with pytest.raises(TypeError, match="raw must be bytes"):
        Resource(ref=ref, raw="x", media_type="text/plain", data="x")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="media_type is required"):
        Resource(ref=ref, raw=b"x", media_type="", data="x")
    with pytest.raises(TypeError, match="text must be"):
        Resource(ref=ref, raw=b"x", media_type="text/plain", data="x", text=1)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="metadata must be"):
        Resource(ref=ref, raw=b"x", media_type="text/plain", data="x", metadata=[])  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="fingerprint must be"):
        Resource(ref=ref, raw=b"x", media_type="text/plain", data="x", fingerprint=1)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="provenance must be"):
        Resource(ref=ref, raw=b"x", media_type="text/plain", data="x", provenance="x")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="from_text text"):
        Resource.from_text(1)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("filename", "content", "media_type", "data"),
    [
        ("value.txt", "hello", "text/plain", "hello"),
        ("value.md", "# Hello", "text/markdown", "# Hello"),
        ("value.json", '{"a": 1}', "application/json", {"a": 1}),
        ("value.toml", "a = 1\n", "application/toml", {"a": 1}),
        ("value.yaml", "a: 1\n", "application/yaml", {"a": 1}),
    ],
)
def test_load_resource_decodes_known_formats(
    tmp_path: Path,
    filename: str,
    content: str,
    media_type: str,
    data: object,
) -> None:
    path = tmp_path / filename
    path.write_text(content)

    resource = load_resource(path)

    assert resource.media_type == media_type
    assert resource.text == content
    assert resource.data == data
    assert resource.provenance is not None
    assert resource.provenance.resolved_uri == str(path.resolve())
    assert resource.provenance.byte_length == len(content.encode())


def test_media_type_override_decodes_unknown_extension(tmp_path: Path) -> None:
    path = tmp_path / "content.unknown"
    path.write_text('{"valid": true}')

    resource = load_resource(path, media_type="application/json")

    assert resource.data == {"valid": True}


def test_unknown_extension_uses_binary_codec(tmp_path: Path) -> None:
    path = tmp_path / "content.unknown"
    path.write_bytes(b"\x00\x01")

    resource = load_resource(path)

    assert resource.media_type == "application/octet-stream"
    assert resource.text is None
    assert resource.data == b"\x00\x01"


@pytest.mark.parametrize(
    ("filename", "content", "message"),
    [
        ("bad.json", "{", "invalid JSON"),
        ("bad.toml", "[bad", "invalid TOML"),
        ("bad.yaml", "key: [", "invalid YAML"),
    ],
)
def test_invalid_structured_resource_has_clear_error(
    tmp_path: Path, filename: str, content: str, message: str
) -> None:
    path = tmp_path / filename
    path.write_text(content)

    with pytest.raises(ResourceDecodeError, match=message):
        load_resource(path)


def test_invalid_text_encoding_has_clear_error(tmp_path: Path) -> None:
    path = tmp_path / "bad.txt"
    path.write_bytes(b"\xff")

    with pytest.raises(ResourceDecodeError, match="could not decode"):
        load_resource(path)


def test_missing_file_is_wrapped(tmp_path: Path) -> None:
    with pytest.raises(ResourceLoadError, match="could not read resource"):
        load_resource(tmp_path / "missing.txt")


def test_resource_policy_restricts_roots(tmp_path: Path) -> None:
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("no")
    policy = ResourcePolicy(allowed_roots=(allowed,))

    with pytest.raises(ResourcePolicyError, match="outside allowed roots"):
        load_resource(outside, policy=policy)


def test_resource_policy_rejects_large_files(tmp_path: Path) -> None:
    path = tmp_path / "large.txt"
    path.write_text("1234")

    with pytest.raises(ResourceTooLargeError, match="maximum is 3"):
        load_resource(path, policy=ResourcePolicy(max_bytes=3))


def test_resource_policy_validation() -> None:
    with pytest.raises(ValueError, match="positive integer"):
        ResourcePolicy(max_bytes=0)
    with pytest.raises(ValueError, match="positive integer"):
        ResourcePolicy(max_bytes=True)
    with pytest.raises(TypeError, match="allow_remote"):
        ResourcePolicy(allow_remote=1)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="allow_symlinks"):
        ResourcePolicy(allow_symlinks=1)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="allow_absolute_paths"):
        ResourcePolicy(allow_absolute_paths=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="allowed_media_types"):
        ResourcePolicy(allowed_media_types=frozenset({""}))


def test_resource_policy_can_restrict_absolute_paths_and_media_types(tmp_path: Path) -> None:
    path = tmp_path / "value.txt"
    path.write_text("text")
    with pytest.raises(ResourcePolicyError, match="absolute resource paths"):
        load_resource(path, policy=ResourcePolicy(allow_absolute_paths=False))
    with pytest.raises(ResourcePolicyError, match="media type"):
        load_resource(
            path,
            policy=ResourcePolicy(allowed_media_types=frozenset({"application/json"})),
        )


def test_symlink_can_be_disabled(tmp_path: Path) -> None:
    target = tmp_path / "target.txt"
    target.write_text("content")
    link = tmp_path / "link.txt"
    try:
        link.symlink_to(target)
    except OSError:
        pytest.skip("symlinks are not available")

    with pytest.raises(ResourcePolicyError, match="symbolic links"):
        load_resource(link, policy=ResourcePolicy(allow_symlinks=False))


@pytest.fixture
def linked_folder(tmp_path: Path) -> Path:
    """``linked/prompts/a.txt``, where ``linked`` is a link to the folder ``real``."""
    (tmp_path / "real" / "prompts").mkdir(parents=True)
    (tmp_path / "real" / "prompts" / "a.txt").write_text("content")
    try:
        (tmp_path / "linked").symlink_to(tmp_path / "real", target_is_directory=True)
    except OSError:
        pytest.skip("symlinks are not available")
    return tmp_path / "linked"


def test_a_linked_folder_on_the_way_is_a_symlink_too(
    linked_folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    policy = ResourcePolicy(allow_symlinks=False)
    with pytest.raises(ResourcePolicyError, match=r"symbolic links are not allowed: .*linked$"):
        load_resource(linked_folder / "prompts" / "a.txt", policy=policy)
    with pytest.raises(ResourcePolicyError, match="symbolic links"):
        ResourceResolver(policy=policy).load_directory(linked_folder / "prompts")
    monkeypatch.chdir(linked_folder.parent)
    with pytest.raises(ResourcePolicyError, match="symbolic links"):
        load_resource("linked/prompts/a.txt", policy=policy)
    assert load_resource("real/prompts/a.txt", policy=policy).text == "content"


def test_a_link_on_the_way_to_an_allowed_root_is_followed(linked_folder: Path) -> None:
    root = linked_folder / "prompts"
    policy = ResourcePolicy(allow_symlinks=False, allowed_roots=(root,))
    assert load_resource(root / "a.txt", policy=policy).text == "content"
    named = ResourcePolicy(allow_symlinks=False, allowed_roots=(linked_folder,))
    assert named.check_path(linked_folder) == linked_folder.resolve()
    (root / "more").symlink_to(root, target_is_directory=True)
    with pytest.raises(ResourcePolicyError, match=r"symbolic links are not allowed: .*more$"):
        load_resource(root / "more" / "a.txt", policy=policy)


def test_a_link_of_the_system_is_followed() -> None:
    """``/tmp`` is a link on macOS, and ``/bin`` on most Linux."""
    links = [place for place in Path("/").iterdir() if place.is_symlink() and place.is_dir()]
    if not links:
        pytest.skip("no link at the top of this file system")
    for path in (links[0], links[0] / "no-such-file.txt"):
        assert ResourcePolicy(allow_symlinks=False).check_path(path) == path.resolve()


def test_remote_resources_are_disabled_before_loader_lookup() -> None:
    with pytest.raises(ResourceLoadError, match="remote resources are disabled"):
        load_resource("https://example.com/prompt.txt")


def test_unknown_scheme_lists_registered_loaders() -> None:
    with pytest.raises(ResourceLoadError, match="no resource loader"):
        load_resource(ResourceRef(uri="custom://prompt"))


def test_package_resource_loader_reads_packaged_schema() -> None:
    resource = load_resource(
        ResourceRef(
            uri=(
                "package://ai_arch_toolkit/toolkit/prompts/schemas/prompt-manifest-v1.schema.json"
            )
        )
    )
    assert resource.data["properties"]["version"] == {"const": 1}
    assert resource.provenance is not None
    assert resource.provenance.loader == "package"


@pytest.mark.parametrize(
    "uri",
    [
        "package://ai_arch_toolkit",
        "package:///schema.json",
        "package://ai_arch_toolkit/../pyproject.toml",
        "package://ai_arch_toolkit/%2e%2e/pyproject.toml",
        "package://missing_package/value.json",
        "package://ai_arch_toolkit/missing.json",
    ],
)
def test_invalid_package_resources_are_wrapped(uri: str) -> None:
    with pytest.raises(ResourceLoadError):
        load_resource(ResourceRef(uri=uri))


def test_load_resource_rejects_conflicting_resolver_and_policy(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="either resolver or policy"):
        load_resource(
            tmp_path / "x.txt",
            resolver=ResourceResolver(),
            policy=ResourcePolicy(),
        )


def test_resource_ref_rejects_separate_overrides(tmp_path: Path) -> None:
    ref = ResourceRef.from_path(tmp_path / "x.txt")

    with pytest.raises(ValueError, match="overrides cannot be used"):
        load_resource(ref, media_type="text/plain")
    with pytest.raises(ValueError, match="overrides cannot be used"):
        load_resource(ref, encoding="latin-1")


def test_custom_codec_and_extension(tmp_path: Path) -> None:
    class UpperCodec:
        name = "upper"

        def decode(self, raw, ref):
            from ai_arch_toolkit.toolkit.resources._codecs import DecodedResource

            text = raw.decode(ref.encoding).upper()
            return DecodedResource(data=text, text=text)

    path = tmp_path / "value.upper"
    path.write_text("hello")
    resolver = ResourceResolver()
    resolver.register_codec("text/x-upper", UpperCodec(), extensions=("upper",))

    resource = resolver.resolve(path)

    assert resource.media_type == "text/x-upper"
    assert resource.data == "HELLO"
    assert resource.provenance.codec == "upper"


def test_custom_serializer_is_isolated_per_resolver() -> None:
    class UpperSerializer:
        name = "upper"

        def serialize(self, value):
            return str(value).upper()

    resolver = ResourceResolver()
    resolver.register_serializer("upper", UpperSerializer())
    assert resolver.serializers.resolve("upper").serialize("hello") == "HELLO"
    with pytest.raises(ValueError, match="unknown resource serializer"):
        ResourceResolver().serializers.resolve("upper")


def test_codec_registration_validation() -> None:
    resolver = ResourceResolver()
    with pytest.raises(ValueError, match="media type"):
        resolver.register_codec("", object())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="extensions"):
        resolver.register_codec("text/x-test", object(), extensions=("",))  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="scheme"):
        resolver.register_loader(1, object())  # type: ignore[arg-type]


def test_custom_loader() -> None:
    class CustomLoader:
        name = "custom"

        def load(self, ref, policy):
            raw = b'{"loaded": true}'
            policy.check_size(len(raw), uri=ref.uri)
            return raw, ref.uri

    resolver = ResourceResolver()
    resolver.register_loader("custom", CustomLoader())

    resource = resolver.resolve(ResourceRef(uri="custom://value", media_type="application/json"))

    assert resource.data == {"loaded": True}
    assert resource.provenance.loader == "custom"


def test_load_directory_is_sorted_by_relative_path(tmp_path: Path) -> None:
    (tmp_path / "z").mkdir()
    (tmp_path / "a").mkdir()
    (tmp_path / "z" / "same.txt").write_text("z")
    (tmp_path / "a" / "same.txt").write_text("a")

    resources = load_resources(tmp_path, recursive=True)

    assert [Path(resource.ref.uri).relative_to(tmp_path).as_posix() for resource in resources] == [
        "a/same.txt",
        "z/same.txt",
    ]


def test_load_directory_filters_extensions(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("A")
    (tmp_path / "b.json").write_text(json.dumps({"b": 1}))

    resources = load_resources(tmp_path, extensions={".json"})

    assert len(resources) == 1
    assert resources[0].data == {"b": 1}


def test_load_resources_accepts_existing_resolver_and_rejects_policy_too(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("A")
    resolver = ResourceResolver(policy=ResourcePolicy(allowed_roots=(tmp_path,)))
    assert load_resources(tmp_path, resolver=resolver)[0].text == "A"
    with pytest.raises(ValueError, match="either resolver or policy"):
        load_resources(tmp_path, resolver=resolver, policy=ResourcePolicy())


def test_explicit_unregistered_media_type_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "value.txt"
    path.write_text("x")
    with pytest.raises(ResourceDecodeError, match="no resource codec"):
        load_resource(path, media_type="text/x-missing")


def test_yaml_dependency_error_is_actionable(tmp_path: Path) -> None:
    path = tmp_path / "data.yaml"
    path.write_text("key: value")

    with patch.dict("sys.modules", {"yaml": None}), pytest.raises(ImportError, match=r"\[yaml\]"):
        load_resource(path)


def _package(root: Path, name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """An installed package that says when it is imported, with one inside it."""
    for directory in (root / name, root / name / "inner"):
        directory.mkdir()
        (directory / "__init__.py").write_text(f"raise RuntimeError('{name} was imported')")
        (directory / "note.txt").write_text(directory.name)
    monkeypatch.syspath_prepend(root)
    importlib.invalidate_caches()


def test_reading_a_file_of_a_package_does_not_import_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _package(tmp_path, "loud_package", monkeypatch)

    outer = load_resource(ResourceRef(uri="package://loud_package/note.txt"))
    inner = load_resource(ResourceRef(uri="package://loud_package.inner/note.txt"))

    assert (outer.text, inner.text) == ("loud_package", "inner")
    assert not [name for name in sys.modules if name.startswith("loud_package")]


def test_a_file_beside_a_module_is_read_without_importing_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _package(tmp_path, "loud_app", monkeypatch)
    for module in (tmp_path / "loud_module.py", tmp_path / "loud_app" / "main.py"):
        module.write_text("raise RuntimeError('imported')")
    (tmp_path / "note.txt").write_text("beside")

    assert load_resource(ResourceRef(uri="package://loud_module/note.txt")).text == "beside"
    assert load_resource(ResourceRef(uri="package://loud_app.main/note.txt")).text == "loud_app"
    with pytest.raises(ResourceLoadError, match="'loud_module' is not a package"):
        load_resource(ResourceRef(uri="package://loud_module.inner/note.txt"))
    assert not [name for name in sys.modules if name.startswith("loud_")]


def test_a_folder_of_a_package_needs_no_init_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _package(tmp_path, "loud_package", monkeypatch)
    prompts = tmp_path / "loud_package" / "prompts" / "deep"
    prompts.mkdir(parents=True)
    (prompts.parent / "p.md").write_text("a prompt")
    (prompts / "d.md").write_text("a deep one")
    (prompts / "module.py").write_text("raise RuntimeError('imported')")
    with zipfile.ZipFile(tmp_path / "zipped.zip", "w") as archive:
        archive.writestr("zipped_app/__init__.py", "raise RuntimeError('imported')")
        archive.writestr("zipped_app/prompts/p.md", "from a zip")
    monkeypatch.syspath_prepend(tmp_path / "zipped.zip")
    importlib.invalidate_caches()

    zipped = load_resource(ResourceRef(uri="package://zipped_app.prompts/p.md"))
    beside = load_resource(ResourceRef(uri="package://loud_package.prompts.deep.module/d.md"))
    first = load_resource(ResourceRef(uri="package://loud_package.prompts/p.md"))
    deep = load_resource(ResourceRef(uri="package://loud_package.prompts.deep/d.md"))

    assert (first.text, deep.text) == ("a prompt", "a deep one")
    assert (zipped.text, beside.text) == ("from a zip", "a deep one")
    with pytest.raises(ResourceLoadError, match=r"no package named 'loud_package\.absent'"):
        load_resource(ResourceRef(uri="package://loud_package.absent/p.md"))
    assert not [name for name in sys.modules if name.startswith("loud_package")]


@pytest.mark.parametrize("error", [KeyError, ModuleNotFoundError])
def test_a_finder_that_needs_the_package_imported_leaves_the_folder_to_the_loader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: type[Exception]
) -> None:
    """Of a folder without ``__init__.py``, Python answers a ``KeyError`` up to 3.14, and a
    ``ModuleNotFoundError`` that names the package from 3.15 on."""
    _package(tmp_path, "loud_package", monkeypatch)
    (tmp_path / "loud_package" / "prompts").mkdir()
    (tmp_path / "loud_package" / "prompts" / "p.md").write_text("a prompt")

    class Finder:
        def find_spec(self, name: str, path: object = None, target: object = None) -> None:
            if name == "loud_package.prompts":
                raise error() if error is KeyError else ModuleNotFoundError(name="loud_package")

    monkeypatch.setattr(sys, "meta_path", [Finder(), *sys.meta_path])

    assert load_resource(ResourceRef(uri="package://loud_package.prompts/p.md")).text == "a prompt"


def test_a_finder_that_lacks_a_module_of_its_own_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _package(tmp_path, "loud_package", monkeypatch)

    class Finder:
        def find_spec(self, name: str, path: object = None, target: object = None) -> None:
            if name == "loud_package.inner":
                raise ModuleNotFoundError("the finder needs 'missing_dependency'", name="missing")

    monkeypatch.setattr(sys, "meta_path", [Finder(), *sys.meta_path])

    with pytest.raises(ResourceLoadError, match="missing_dependency"):
        load_resource(ResourceRef(uri="package://loud_package.inner/note.txt"))


def test_a_zipped_and_a_namespace_package_are_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with zipfile.ZipFile(tmp_path / "zipped.zip", "w") as archive:
        archive.writestr("zipped_package/__init__.py", "raise RuntimeError('imported')")
        archive.writestr("zipped_package/note.txt", "from a zip")
    (tmp_path / "bare_package").mkdir()
    (tmp_path / "bare_package" / "note.txt").write_text("no __init__")
    monkeypatch.syspath_prepend(tmp_path / "zipped.zip")
    monkeypatch.syspath_prepend(tmp_path)
    importlib.invalidate_caches()

    texts = [
        load_resource(ResourceRef(uri=f"package://{name}/note.txt")).text
        for name in ("zipped_package", "bare_package")
    ]

    assert texts == ["from a zip", "no __init__"]


def test_a_policy_says_which_packages_may_be_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _package(tmp_path, "asked_package", monkeypatch)
    outer = ResourceRef(uri="package://asked_package/note.txt")
    inner = ResourceRef(uri="package://asked_package.inner/note.txt")

    allowed = ResourcePolicy(allowed_packages=frozenset({"asked_package"}))
    assert [load_resource(ref, policy=allowed).text for ref in (outer, inner)] == [
        "asked_package",
        "inner",
    ]
    for packages in ({"asked_package.inner"}, {"asked"}, set[str]()):
        with pytest.raises(ResourcePolicyError, match="'asked_package' are not allowed"):
            load_resource(outer, policy=ResourcePolicy(allowed_packages=frozenset(packages)))
    with pytest.raises(TypeError, match="a set of names, not text"):
        ResourcePolicy(allowed_packages="asked_package")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-empty strings"):
        ResourcePolicy(allowed_packages=frozenset({""}))


def test_an_extension_is_taken_with_or_without_its_dot(tmp_path: Path) -> None:
    (tmp_path / "a.md").write_text("A")
    (tmp_path / "b.txt").write_text("B")

    for extensions in ({"md"}, {".md"}, {"MD"}):
        assert [r.text for r in load_resources(tmp_path, extensions=extensions)] == ["A"]


def test_files_without_an_extension_can_be_asked_for(tmp_path: Path) -> None:
    (tmp_path / "LICENSE").write_text("L")
    (tmp_path / "b.txt").write_text("B")

    found = load_resources(tmp_path, extensions={""})

    assert [resource.raw for resource in found] == [b"L"]
