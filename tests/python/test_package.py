"""Packaging: version single source, typing files and wheel contents."""

from __future__ import annotations

import importlib.metadata
import pathlib
import re

import magicq

ROOT = pathlib.Path(__file__).resolve().parents[2]


def header_version() -> str:
    text = (ROOT / "include" / "magicq" / "version.hpp").read_text()
    parts = [re.search(rf"#define MAGICQ_VERSION_{p} (\d+)", text).group(1) for p in ("MAJOR", "MINOR", "PATCH")]
    return ".".join(parts)


def test_version_has_one_source():
    assert magicq.__version__ == importlib.metadata.version("magicq")
    assert magicq.__version__ == header_version()


def test_typing_files_are_installed():
    package = pathlib.Path(magicq.__file__).parent
    assert (package / "py.typed").is_file()
    stub = package / "_core.pyi"
    assert stub.is_file()
    text = stub.read_text()
    assert "class State" in text and "def moments(" in text


def test_package_contains_only_runtime_files():
    package = pathlib.Path(magicq.__file__).parent
    suffixes = {p.suffix for p in package.rglob("*") if p.is_file()}
    assert not suffixes & {".csv", ".cpp", ".hpp", ".h", ".cmake", ".txt"}
    files = importlib.metadata.files("magicq") or []
    licenses = {f.name for f in files if "licenses" in str(f)}
    assert {"LICENSE", "COPYING.MPL2", "COPYING.APACHE"} <= licenses


def test_public_names():
    for name in magicq.__all__:
        assert hasattr(magicq, name), name
    assert issubclass(magicq.ConcurrentAccessError, RuntimeError)
