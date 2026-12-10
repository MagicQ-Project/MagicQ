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
    # The stub generator drops module attributes named __version__; the pattern file adds it.
    assert "__version__: str" in text


def test_package_contains_only_runtime_files():
    package = pathlib.Path(magicq.__file__).parent
    suffixes = {p.suffix for p in package.rglob("*") if p.is_file()}
    assert not suffixes & {".csv", ".cpp", ".hpp", ".h", ".cmake", ".txt"}


def test_license_files_cover_the_compiled_code():
    # MagicQ, Eigen and its header notices, nanobind with robin-map, which the build links
    # statically into magicq._core, and the runtimes that the Windows and musllinux wheels
    # carry. Every License-File entry names a file that the installed distribution contains.
    meta = importlib.metadata.metadata("magicq")
    entries = set(meta.get_all("License-File") or [])
    assert {
        "LICENSE",
        "third_party/eigen/COPYING.MPL2",
        "third_party/eigen/COPYING.APACHE",
        "third_party/eigen/COPYING.BSD",
        "third_party/licenses/eigen-file-notices.txt",
        "third_party/licenses/nanobind-LICENSE",
        "third_party/licenses/nanobind-file-notices.txt",
        "third_party/licenses/robin-map-LICENSE",
        "third_party/licenses/msvc-runtime-NOTICE.txt",
        "third_party/licenses/gcc-runtime-NOTICE.txt",
    } <= entries
    installed = {f.as_posix() for f in importlib.metadata.files("magicq") or []}
    missing = [
        e for e in entries if not any(f.endswith(f".dist-info/licenses/{e}") for f in installed)
    ]
    assert not missing
    expression = meta["License-Expression"]
    assert set(expression.split(" AND ")) == {
        "MIT",
        "MPL-2.0",
        "Apache-2.0",
        "BSD-3-Clause",
        "LicenseRef-Eigen-File-Notices",
    }


def test_public_names():
    for name in magicq.__all__:
        assert hasattr(magicq, name), name
    assert issubclass(magicq.ConcurrentAccessError, RuntimeError)
