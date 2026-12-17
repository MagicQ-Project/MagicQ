# Changelog

All notable changes to MagicQ are recorded in this file. The format follows
[Keep a Changelog 1.1.0](https://keepachangelog.com/en/1.1.0/). Starting with 0.1.0, release
numbers follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html) and are tagged
`vMAJOR.MINOR.PATCH`. The earlier tag `v0` predates this scheme.

## [Unreleased]

### Added

- C++ and Python support tables for dense subsystems. Reuse the table
  across independent terminal depolarization profiles. Select a single
  mask with `table.region(mask)` on the CPU or keep all masks on CUDA
  with `magicq.gpu.support_moments`. On the CPU, `table.scan(profiles)`
  packs all settings into a NumPy array with an explicit row limit.
- Mixed-state MPO sweeps for contiguous interval moments and projection
  tests, with bounds on left endpoints and workspace.
- A matched-purity noise example, bilingual instructions, an independent
  local check and reproducible CPU and GPU comparisons.
- Strict numerical CSV checks, native and Python regression tests, and
  offline execution of all seven research notebooks.

### Fixed

- Improved pivot selection for nearly dependent columns in the three-qubit
  robustness solver. A regression test reproduces a degenerate optimum from
  a noisy circuit.

## [0.7.0] - 2026-12-17

The previous public release was 0.2.0. Intermediate development builds were
used for validation. The 0.7.0 release brings their changes together.

### Upgrading

| Existing use | With 0.7.0 |
|---|---|
| Python CPU workflows | Upgrade with `python -m pip install -U magicq`. NumPy is the only required runtime dependency. |
| `dmrg(h, initial, options)` | Retains the native `GroundState` result. Use `dmrg(h, chi=64)` for the new convenience methods. |
| C++ applications linked to 0.2.0 | Rebuild against the 0.7.0 headers and library. The layout of `Moments` changed. |
| NVIDIA or PyTorch | Select one matching CUDA extra, or install PyTorch for the desired device. |

### Added

- Spin models under `magicq.models`, a model-based DMRG interface with local measurements, and `magicq.diagnostics()`.
- Five executable examples covering noise, relaxation, criticality, transport and derivatives. English and Chinese guides link each result to its notebook.

- Automatic factorization of two-site spin operators in large DMRG sweeps and grouped transfers for Pauli strings.
- Fused CUDA reorthogonalization for real double precision. The CPU solver retries an unconverged SVD on the transpose of a finite matrix.
- Rank-2048 checks, precision-matched GPU spin-chain comparisons and physical-device validation for independent CUDA workers.

- Real-gauge DMRG for exactly real inputs, bounded channel accumulation for large local solves and earlier Krylov checks for large vectors.
- Optional segment replay for reduced density matrices and their magic witnesses. Large closed environments share an intermediate across both derivatives on CUDA.
- Independent Schmidt-rank verification, live memory measurements and precision-matched comparisons of DMRG and tensor contractions.
- Regression checks for real DMRG followed by complex TDVP and for cold-start nested PyTorch transforms.

- First-order PyTorch gradients through two-site DMRG, TDVP and complex periodic CTMRG sweeps. TDVP and CTMRG support activation recomputation.
- Portable XOR row shards with input fingerprints and checked host reduction across independent CUDA workers.
- Reference checks for local gradients and solver comparisons against exact spin-chain and square-lattice densities.

- Two-site DMRG and real-time TDVP with local Krylov solvers, plus directional CTMRG on complex periodic cells.
- CUDA row partitioning for one state, sample partitioning for batches and device scheduling for independent CTMRG cells.
- Differentiable PyTorch measurements, channels, gates and local MPS observables with Metal support.
- Experimental ROCm paths and hardware-specific acceptance checks.

- Optional CUDA kernels for exact Pauli moments, batched noisy dynamics and open-chain TEBD.
- CPU batch measurements, portable device selection and scans of terminal local depolarization.
- Versioned MPS checkpoints, restartable XXZ runs and a finite TeNPy import adapter.

### Changed

- Dense moments now return both second- and fourth-power weight spectra. Recompile C++ clients against the 0.7.0 ABI.
- Improve shape and layout errors for borrowed buffers.

## [0.2.0] - 2026-12-16

### Added

- A noisy-state notebook, bilingual tensor examples and built-in Python help for every public name.
- Mixed local dimensions in periodic cells, one-site CTM density matrices and complex two-site gates via `full_update_gate`. See the [qubit–qutrit example](python/examples/qudit.py).

- Directional CTMRG for complex periodic cells, shared cell measurements and CTM-based Full Update with independent environment and local fit diagnostics.

- Fixed-charge XXZ DMRG and TDVP, sparse charge boundaries, complex periodic cells and environment-weighted two-site updates.

- Charge-resolved XXZ evolution, finite square-lattice time evolution and single-site C4v iPEPS with CTMRG. The Python names are `tebd_u1`, `tebd_2d` and `IPEPS`.

- Two-site TDVP and second-order XXZ TEBD with time series diagnostics.
- Finite PEPS exact contractions, local density matrices and compressed boundary estimates.
- Python examples and a CPU scaling driver for chains and grids.

### Changed

- DMRG uses tridiagonal Ritz solves and selective residual checks. Larger sweeps on macOS can use Accelerate.

- The installation page and the README say that a source build of the Python module needs the
  Python development headers, which most Linux distributions package separately.

## [0.1.1] - 2026-12-10

A patch release for 0.1.0. It adds the license files that the 0.1.0 distributions lacked,
fixes a use-after-free, a stack overflow on small thread stacks, a thread-safety bug and the
type stub, reduces the memory traffic of `fourth_moment`, and adds wheels for four more
platforms. The C++ API is unchanged.

### Added

- Wheels for Linux aarch64 (manylinux2014), musllinux_1_2 x86_64 and aarch64, and macOS
  x86_64, each built and tested natively on a runner of its architecture. With the platforms
  of 0.1.0, a release now has wheels for CPython 3.9 to 3.15 on seven platforms.
- `third_party/licenses`: the licenses of nanobind (BSD-3-Clause) and robin-map (MIT), which
  the extension links statically, the notices of individual Eigen and nanobind files, and
  notices for the runtime libraries that some wheels contain: the Microsoft Visual C++ runtime
  in the Windows wheels, and the GCC runtime in the musllinux wheels with the texts of the GCC
  Runtime Library Exception and the GPL version 3. A native `cmake --install` also installs
  the Eigen header notices.
- `python.yml` type-checks the installed package with `mypy --strict`.
- Documentation and Changelog links in the package metadata.
- The CTest `fourth_moment_independent` checks `fourth_moment` against explicit Pauli-string
  sums, closed forms for stabilizer, T-product and maximally mixed states, and `moments`, for
  a range of radix and cache-block settings and several worker counts.

### Changed

- `fourth_moment` no longer copies a complex pure state into two expanded arrays (64 bytes per
  amplitude, 16 MiB at 18 qubits). The kernel reads the amplitudes in place and forms each
  product a conj(b) with two-lane shuffles, using the same products and sums as before.
- When the transform stages that cross cache blocks need more than one sweep, `fourth_moment`
  now runs them strip by strip through a small buffer, avoiding repeated whole-array sweeps for
  those stages. With the default tuning this applies to pure states from 16 qubits and to density
  matrices from 13 qubits. There only the order in which fourth powers are added changes; below
  these sizes the arithmetic is unchanged. The value still does not depend on the worker count.
- The constructors of `State`, `MPS` and `MPO` release the GIL.
- `release_check.py` requires the project name `magicq` and, given `--python`, exactly one
  wheel for each platform and CPython. It accepts only CPython tags for `--python`, rejects
  universal2 wheels and wheels with a platform tag outside the given platforms, and checks the
  tags in each wheel's `.dist-info/WHEEL` against its file name. `wheels.yml` and
  `release.yml` pass the full list.
- A source build needs nanobind 2.9 or later, whose stub generator writes NumPy array types
  as `NDArray`.
- `wheels.yml` also runs for pull requests that change the native sources, the bundled Eigen
  or the Python tests, and `python.yml` also tests CPython 3.15.
- The documentation lists the C++ names that have no Python binding.

### Fixed

- `MPS.qubits()`, `MPO.qubits()` and their `repr` read the site count without the read guard,
  so they could race with `apply()` in another thread. Like the other readers, they now raise
  `magicq.ConcurrentAccessError` while another thread changes the object.
- The 0.1.0 distributions lacked the nanobind and robin-map licenses and the notices of some
  Eigen headers, and their license expression omitted BSD-3-Clause. The expression is now
  `MIT AND MPL-2.0 AND Apache-2.0 AND BSD-3-Clause AND LicenseRef-Eigen-File-Notices`, and
  every distribution carries the files it names.
- The type stub passes `mypy --strict`. It declares `__version__`, `MPS.tensors()` and
  `MPO.tensors()` return `list[NDArray[complex128]]`, and `moments` and `fourth_moment` have
  one overload for a borrowed array (1-D for a state vector, 2-D for a density matrix) instead
  of two overlapping ones.
- `Density.mixture`, `MPO.mixture` and `MPO.product` read their elements after these had been
  freed when the sequence argument, neither a list nor a tuple, created its elements on
  access. Each element now stays referenced until its value has been copied.
- Network evolution could overflow a small thread stack. Eigen kept temporaries of up to
  128 KiB on the stack, and musl gives new threads 128 KiB, a size that CPython 3.13 and older
  keep for Python threads there. MagicQ now compiles Eigen with
  `EIGEN_STACK_ALLOCATION_LIMIT=16384`, so larger temporaries go to the heap.

## [0.1.0] - 2026-12-08

First release on [PyPI](https://pypi.org/project/magicq/) (`python -m pip install magicq`)
and the first with the Python module, tagged `v0.1.0`. The prebuilt wheels target standard
CPython 3.9 to 3.15 on Linux x86_64 (manylinux2014, glibc 2.17 or later), macOS 11 or later on
Apple silicon and Windows x64. A source build from the sdist can be tried on other platforms;
free-threaded CPython is untested.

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
  - `wheels.yml`: the sdist and wheels for CPython 3.9 to 3.15 on manylinux2014 x86_64,
    macOS arm64 and Windows x64.
  - `release.yml`: releases from SemVer tags with checksums and build-provenance
    attestations, and publishes to TestPyPI and PyPI through Trusted Publishing once a
    maintainer opts in.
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
- The README is rewritten for new users and installs the Python package from PyPI.
  `CITATION.cff` now names the software author and describes 0.1.0.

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

[Unreleased]: https://github.com/MagicQ-Project/MagicQ/compare/v0.7.0...HEAD
[0.7.0]: https://github.com/MagicQ-Project/MagicQ/compare/v0.2.0...v0.7.0
[0.2.0]: https://github.com/MagicQ-Project/MagicQ/compare/v0.1.1...v0.2.0
[0.1.1]: https://github.com/MagicQ-Project/MagicQ/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/MagicQ-Project/MagicQ/compare/v0...v0.1.0
[v0]: https://github.com/MagicQ-Project/MagicQ/releases/tag/v0
