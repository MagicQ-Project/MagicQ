# Changelog

All notable changes to MagicQ are recorded in this file. The format follows
[Keep a Changelog 1.1.0](https://keepachangelog.com/en/1.1.0/). Starting with 0.1.0, release
numbers follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html) and are tagged
`vMAJOR.MINOR.PATCH`. The earlier tag `v0` predates this scheme.

## [Unreleased]

This work is planned to become 0.1.0. It is not tagged, and nothing has been uploaded to PyPI
or any other package index.

### Added

- Python package `magicq`: the nanobind extension `magicq._core`, built with
  scikit-build-core. It exposes the C++ API under the same names and ships type stubs
  (`py.typed`, `_core.pyi`). Native work runs with the GIL released. A method that changes an
  object raises `magicq.ConcurrentAccessError` instead of waiting when another thread is using
  that object. `moments` and `fourth_moment` read C-contiguous complex128 NumPy arrays in
  place.
- Python examples in `python/examples` and a pytest suite in `tests/python`.
- A single version source, `include/magicq/version.hpp`, with the macros
  `MAGICQ_VERSION_MAJOR`, `MAGICQ_VERSION_MINOR`, `MAGICQ_VERSION_PATCH`,
  `MAGICQ_VERSION_STRING` and `MAGICQ_VERSION`. CMake, the Python package metadata and
  `magicq.__version__` all read it.
- CMake options `MAGICQ_TESTS`, `MAGICQ_PYTHON`, `MAGICQ_SHARED` and `MAGICQ_INSTALL`.
- `CMakePresets.json` with the `release`, `debug`, `core` and `asan-ubsan` presets (CMake 3.25
  or later).
- A bilingual (English and Chinese) Sphinx documentation site with C++ and Python API
  references. `docs.yml` builds it on every change and publishes it from `main` to
  <https://magicq-project.github.io/MagicQ/>.
- GitHub Actions workflows:
  - `python.yml`: Ruff, plus wheels built and tested on CPython 3.9, 3.13 and 3.14.
  - `wheels.yml`: the sdist and wheels for manylinux2014 x86_64, macOS arm64 and Windows x64.
  - `release.yml`: releases from SemVer tags with checksums and build-provenance
    attestations. Trusted Publishing to TestPyPI and PyPI stays off until a maintainer opts in.
- Editor and lint configuration: `.clang-format`, `.clang-tidy`, `.editorconfig` and
  `ruff.toml`.
- `CONTRIBUTING.md`, issue and pull request templates, and this changelog.

### Changed

- The CMake project version now comes from `version.hpp` (0.1.0; `v0` used 0.0.0), and
  `magicq::version` now holds `"0.1.0"` instead of `"v0"`. Its name and type are unchanged.
  The package version file accepts any 0.1.x for `find_package(MagicQ 0.1 CONFIG)`.
- A top-level build still compiles everything by default. With `add_subdirectory` or
  `FetchContent`, MagicQ builds only the library unless options are set. As a wheel, it builds a
  static library linked into the extension and installs no C++ files.
- The installed CMake package finds `Threads` itself, so a static `libmagicq` links in a
  consumer project.
- The dense moment kernels read states and density matrices through internal read-only views.
  This lets borrowed NumPy arrays share the validation and kernels used for `State` and
  `Density`.
- `ci.yml` now pins its compilers (GCC 14, Clang 18, Apple Clang on macOS arm64) and adds jobs
  for AddressSanitizer with UndefinedBehaviorSanitizer and for `FetchContent` consumers built
  with the minimum CMake version, under a plain CMake parent and a scikit-build parent. The
  installed-package consumer now also checks that the installed header and the CMake package
  versions agree.
- The README is rewritten for new users. `CITATION.cff` now names the software author and the
  commit of the `v0` tag.

## [v0] - 2026-12-07

First public release, published as the
[GitHub release `v0`](https://github.com/MagicQ-Project/MagicQ/releases/tag/v0).

### Added

- A C++17 library for nonstabilizerness on CPUs, installed as the CMake package `MagicQ` with
  the target `MagicQ::magicq`:
  - states and noise: state vectors, density matrices, Pauli-basis densities, and
    depolarizing, dephasing, amplitude-damping and Kraus channels;
  - gates and circuits;
  - streamed Pauli transforms, stabilizer Rényi entropies and Bell magic;
  - Haug–Tarabunga mixed-state witnesses and robustness of magic for up to three qubits;
  - qutrit mana;
  - matrix product states and operators with truncated evolution, Pauli sampling and replica
    contractions, plus DMRG;
  - Ising and replica models;
  - control of the CPU worker count.
- Tutorials in `examples/tutorials`, run by CTest, and further examples in `examples`.
- Many-body applications in `applications`, with archived results in `applications/data` and
  a data guide in `applications/README.md`.
- CPU benchmarks and timing data in `benchmarks`, and Slurm job scripts in `hpc`.
- Vendored Eigen 5.0.1 headers with their upstream license notices, for offline builds.
- Continuous integration on Ubuntu and macOS: build, CTest, install, and an installed-package
  consumer.
- MIT license and `CITATION.cff`.

[Unreleased]: https://github.com/MagicQ-Project/MagicQ/compare/v0...HEAD
[v0]: https://github.com/MagicQ-Project/MagicQ/releases/tag/v0
