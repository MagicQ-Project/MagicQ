<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/MagicQ-Project/MagicQ/main/docs/brand/magicq-dark.svg">
    <img alt="MagicQ" width="300" src="https://raw.githubusercontent.com/MagicQ-Project/MagicQ/main/docs/brand/magicq.svg">
  </picture>
</h1>

[![C++ verification](https://github.com/MagicQ-Project/MagicQ/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/MagicQ-Project/MagicQ/actions/workflows/ci.yml)
[![Python package](https://github.com/MagicQ-Project/MagicQ/actions/workflows/python.yml/badge.svg?branch=main)](https://github.com/MagicQ-Project/MagicQ/actions/workflows/python.yml)
[![Documentation](https://github.com/MagicQ-Project/MagicQ/actions/workflows/docs.yml/badge.svg?branch=main)](https://magicq-project.github.io/MagicQ/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/MagicQ-Project/MagicQ/blob/main/LICENSE)
[![C++17](https://img.shields.io/badge/C%2B%2B-17-blue.svg)](https://en.cppreference.com/w/cpp/17)
[![PyPI version](https://img.shields.io/pypi/v/magicq.svg)](https://pypi.org/project/magicq/)
[![DOI: none assigned; see CITATION.cff](https://img.shields.io/badge/DOI-unassigned-lightgrey.svg)](https://github.com/MagicQ-Project/MagicQ/blob/main/CITATION.cff)

MagicQ computes the nonstabilizerness ("quantum magic") of pure and mixed quantum states on
CPUs. It is a C++17 library with a Python package that offers most of it under the same
names. It handles dense state vectors and density matrices, noisy circuits, and matrix product
states and operators for spin chains. The repository also contains the programs, archived data
and scripts behind its worked many-body examples.

**Documentation:** [English](https://magicq-project.github.io/MagicQ/en/index.html) ·
[中文](https://magicq-project.github.io/MagicQ/zh/index.html). Both cover installation, a
quickstart, tutorials and the C++ and Python API reference.

> **Release status.** The current release is MagicQ 0.1.1, tagged
> [`v0.1.1`](https://github.com/MagicQ-Project/MagicQ/releases/tag/v0.1.1) on 2026-12-10. MagicQ
> 0.1.0, tagged [`v0.1.0`](https://github.com/MagicQ-Project/MagicQ/releases/tag/v0.1.0) on
> 2026-12-08, was the first release on [PyPI](https://pypi.org/project/magicq/) and the first
> with the Python module. The earlier tag
> [`v0`](https://github.com/MagicQ-Project/MagicQ/releases/tag/v0) contains only the C++ library.

## Installation

MagicQ runs on CPUs under Linux, macOS and Windows. It has no GPU or MPI backend.

### Python package (PyPI)

```bash
python -m pip install magicq
python -c "import magicq; print(magicq.__version__)"
```

The prebuilt wheels for 0.1.1 target standard CPython 3.9 to 3.15 on Linux x86_64 and aarch64
(glibc 2.17 or later, or musl 1.2 or later), macOS 11 or later on Apple silicon and Intel, and
Windows x64. They need no compiler, and pip installs NumPy with them. On other platforms you
can try a source build (see below); these are outside the tested matrix. Free-threaded CPython
is untested.

NumPy 2.3 and later have Linux x86_64 and aarch64 wheels only for glibc 2.27 or later; musl
systems get NumPy wheels for every CPython above. On older glibc systems such as CentOS or
RHEL 7 (glibc 2.17), the MagicQ wheel still installs, and CPython 3.9 and 3.10 still get a
NumPy wheel. On CPython 3.11 to 3.13, install with

```bash
python -m pip install --prefer-binary magicq
```

so that pip takes the NumPy 2.2.6 wheel, the last with glibc 2.17 support, instead of
compiling a newer NumPy. For CPython 3.14 and 3.15 NumPy has no wheel on these systems, so pip
compiles it from source; use CPython 3.13 or earlier there to avoid that.

### C++ library (CMake, works offline)

You need a C++17 compiler and CMake 3.15 or later. Eigen 5.0.1 is vendored in
`third_party/eigen`, so once the sources are on disk the build needs no network access and no
other dependency.

```bash
git clone https://github.com/MagicQ-Project/MagicQ.git
cd MagicQ
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 4
(cd build && ctest --output-on-failure)
./build/magicq_lesson_first
```

By default the build compiles the library, the C++ tests, the tutorials, the applications
and the benchmarks. To build only the library and its tests, add
`-DMAGICQ_EXAMPLES=OFF -DMAGICQ_APPLICATIONS=OFF -DMAGICQ_BENCHMARKS=OFF`. With CMake 3.25
or later, `cmake --workflow --preset core` configures, builds and tests that configuration in
`build/core`.

### Python module from a source checkout (optional)

Where a wheel fits, building from source is optional. You need Python 3.9 or later with its
development headers, and the same C++17 compiler. Most Linux distributions package the headers
separately (`python3-dev` on Debian and Ubuntu, `python3-devel` on Fedora and RHEL). In the
checkout from above:

```bash
python -m pip install .
python -c "import magicq; print(magicq.__version__)"
```

pip downloads the build requirements (scikit-build-core and nanobind) and NumPy, so this step
needs network access. It then compiles the extension and installs `magicq` with its type
stubs. To run the Python tests, install with `python -m pip install ".[test]"` and run
`python -m pytest` from the repository root.

## A first calculation: the T state

The one-qubit state T|+⟩ is the standard magic state. Its second stabilizer Rényi entropy is
M2 = log2(4/3) ≈ 0.415037 bits. Apply 20% depolarizing noise, which gives the maximally mixed
state a weight of 0.2. The second-order witness W2 then becomes negative. A positive W2
certifies magic, so this negative value decides nothing. The exact robustness of magic still
exceeds one: its base-2 logarithm is 0.178072, so the noisy state is still magic.

**Python**

```python
import math
import magicq

psi = magicq.State.plus(1)
magicq.Circuit(1).t(0).apply(psi)          # T|+>
print(magicq.moments(psi).sre2)            # M2 in bits
rho = magicq.Density.pure(psi)
rho.depolarize(0, 0.2)                     # 20% depolarizing noise
print(magicq.moments(rho).witness2)        # W2 in bits: negative, certifies nothing
print(math.log2(magicq.robustness(rho)))   # log2 robustness: positive, still magic
```

```text
0.4150374992788444
-0.12770623059240194
0.17807190511263762
```

**C++** (`t_state.cpp`)

```cpp
#include <cmath>
#include <iostream>
#include <magicq/magicq.hpp>
int main() {
    auto psi = magicq::State::plus(1);
    magicq::Circuit(1).t(0).apply(psi);                 // T|+>
    auto rho = magicq::Density::pure(psi);
    rho.depolarize(0, 0.2);                             // 20% depolarizing noise
    std::cout << magicq::moments(psi).sre2 << ' ' << std::log2(magicq::robustness(rho)) << '\n';
}
```

To compile it in your own CMake project, put `t_state.cpp` and this `CMakeLists.txt` in a
directory `t_state` next to the MagicQ checkout:

```cmake
cmake_minimum_required(VERSION 3.15)
project(t_state LANGUAGES CXX)
find_package(MagicQ CONFIG REQUIRED)
add_executable(t_state t_state.cpp)
target_link_libraries(t_state PRIVATE MagicQ::magicq)
```

Then, from the MagicQ checkout, install the library from the build above and build the
program:

```bash
cmake --install build --prefix "$PWD/install"
cmake -S ../t_state -B ../t_state/build -DCMAKE_PREFIX_PATH="$PWD/install"
cmake --build ../t_state/build
../t_state/build/t_state
```

It prints `0.415037 0.178072`. The tutorial
[`examples/tutorials/first.cpp`](https://github.com/MagicQ-Project/MagicQ/blob/main/examples/tutorials/first.cpp)
also prints ⟨X⟩ and W2; it is the `magicq_lesson_first` program from the build above.
[`python/examples/noisy_t_state.py`](https://github.com/MagicQ-Project/MagicQ/blob/main/python/examples/noisy_t_state.py)
scans the noise strength.

## Features and limits

Include [`magicq/magicq.hpp`](https://github.com/MagicQ-Project/MagicQ/blob/main/include/magicq/magicq.hpp)
for the whole C++ API, or one topic header. Each public header compiles on its own.

| Area | What MagicQ provides | Limits |
| --- | --- | --- |
| States and noise ([`states.hpp`](https://github.com/MagicQ-Project/MagicQ/blob/main/include/magicq/states.hpp)) | State vectors, density matrices and Pauli-basis densities; depolarizing, dephasing, amplitude-damping and general Kraus channels; exact time evolution and Gibbs states | Dense storage: 2^n amplitudes for a state and 4^n entries for a density matrix, in double precision |
| Circuits ([`circuits.hpp`](https://github.com/MagicQ-Project/MagicQ/blob/main/include/magicq/circuits.hpp)) | H, X, Y, Z, S, T, rotations, CNOT, CZ, SWAP and arbitrary gate matrices, applied to states, densities, MPS and MPOs | Qubits only |
| Pure-state magic ([`magic.hpp`](https://github.com/MagicQ-Project/MagicQ/blob/main/include/magicq/magic.hpp)) | Stabilizer Rényi entropies from streamed Pauli transforms, the Pauli-weight spectrum, Bell magic | Exact sums over all 4^n Pauli strings; the run time grows exponentially with n |
| Mixed-state magic ([`magic.hpp`](https://github.com/MagicQ-Project/MagicQ/blob/main/include/magicq/magic.hpp)) | Haug–Tarabunga witnesses, purity-corrected Bell magic, robustness of magic, qutrit mana | Robustness for one to three qubits only: a closed form for one qubit, and a linear program with residual and duality-gap checks for two or three. A negative witness decides nothing. Mana is for dense qutrit states |
| Tensor networks ([`tensor_networks.hpp`](https://github.com/MagicQ-Project/MagicQ/blob/main/include/magicq/tensor_networks.hpp)) | MPS and density-MPO evolution with truncation, Ising and XXZ operator MPOs, DMRG, Pauli sampling of M2 with a Hoeffding interval, exact replica contraction, sampled witnesses | Truncated results depend on the bond cap, so check convergence. When a gate discards more than 1e-24 of the weight, the positivity of a density MPO is checked densely. This check works up to eight sites; a longer chain throws and is left unchanged |
| Models ([`models.hpp`](https://github.com/MagicQ-Project/MagicQ/blob/main/include/magicq/models.hpp)) | The sampled stabilizer entropy of the periodic Ising ring, the two-copy edge replica, the four-replica onset contraction, the diffusive charge kernel and the random gates used by the applications | Specialized to the worked examples below |
| CPU threads ([`parallel.hpp`](https://github.com/MagicQ-Project/MagicQ/blob/main/include/magicq/parallel.hpp)) | Worker count per call. `threads = 0` never exceeds the hardware threads, the affinity mask or the Slurm allocation. `tune_threads` times the actual call. The dense fourth-moment sums give the same result for every worker count | Shared-memory threads in one process. The automatic choice is a guard, not an optimum |
| Python (`import magicq`) | The C++ API under the same names, type stubs, NumPy input and output, the GIL released during native work | CPython 3.9 or later. PyPI wheels target standard CPython 3.9 to 3.15 on Linux x86_64 and aarch64 (glibc and musl), macOS arm64 and x86_64, and Windows x64; elsewhere a source build can be tried. Free-threaded CPython is untested. `models.hpp` (`EdgeReplica`, `ising_ring_moment`, `haar_charge_gate`, `annealed_brickwork_onset`, `diffusive_charge_kernel` and their result types) and `pauli_blocks` with its `PauliBlock` callback are C++ only |

Continuous integration builds and tests the C++ library on Linux (GCC 14, Clang 18) and macOS
arm64 (Apple Clang), and under AddressSanitizer and UndefinedBehaviorSanitizer. It builds and
tests the Python package on Linux and macOS, and type-checks it with `mypy --strict`. Python
wheels are built and tested for Linux x86_64 and aarch64 (manylinux2014 and musllinux_1_2),
macOS arm64 and x86_64, and Windows x64.

## Worked examples and reproducibility data

| Experiment | Smallest useful command from the repository root |
| --- | --- |
| Leone–Oliviero–Hamma pure stabilizer entropy and Clifford invariance | `./build/magicq_classics phase` |
| Howard–Campbell robustness of one to three copies | `./build/magicq_classics copies` |
| A mixed qubit, the stabilizer octahedron and the Haug–Tarabunga witness | `./build/magicq_classics robustness` |
| Veitch et al., Strange and Norrell qutrits under white noise | `./build/magicq_classics mana` |
| Li et al., two-copy entanglement asymmetry on a random geometry | `./build/magicq_mpemba 8 1.5 3 16 731` |
| Liu–Clark, periodic Ising stabilizer entropy density | `./build/magicq_ising 20 1 100000 8111` |
| Xiao–Ryu, infinite-chain early magic density | `./build/magicq_onset` |
| Direct finite-ring test of the annealed and quenched early-time entropies | `./build/magicq_onset_check 6 1000 7` |
| Xiao–Ryu, finite random circuits with exact XOR enumeration | `./build/magicq_diffusion 8 255 4100` |
| Fourth moment of the diffusing conserved charge profile | `./build/magicq_charge_mode` |

The [data guide](https://github.com/MagicQ-Project/MagicQ/blob/main/applications/README.md)
gives the units, ensembles, seeds, measurements and batch commands behind these calculations.
The archived results are in
[`applications/data`](https://github.com/MagicQ-Project/MagicQ/tree/main/applications/data).
The CPU timing programs and their raw measurements are in
[`benchmarks`](https://github.com/MagicQ-Project/MagicQ/tree/main/benchmarks). The
[C++ lessons](https://github.com/MagicQ-Project/MagicQ/tree/main/examples/tutorials) run under
CTest, and the [applications](https://github.com/MagicQ-Project/MagicQ/tree/main/applications)
use only the installed public API.

## Citing MagicQ

If MagicQ contributes to your work, please cite the software version you used.
[`CITATION.cff`](https://github.com/MagicQ-Project/MagicQ/blob/main/CITATION.cff) holds the
metadata, and GitHub's "Cite this repository" button reads it. The file describes release
0.1.1, tagged [`v0.1.1`](https://github.com/MagicQ-Project/MagicQ/releases/tag/v0.1.1). No
DOI has been assigned. If you used the earlier C++-only tag `v0`, cite version `v0` instead.
If you use an unreleased checkout, also give the commit hash.

```bibtex
@software{MagicQ_0_1_1,
  author  = {Li, Han-Ze},
  title   = {{MagicQ}},
  version = {0.1.1},
  date    = {2026-12-10},
  year    = {2026},
  url     = {https://github.com/MagicQ-Project/MagicQ/releases/tag/v0.1.1}
}
```

Please also cite the original work behind the measures, models and results you use.

## Contributing

Bug reports, reports of unexpected numerical results and pull requests are welcome. See
[CONTRIBUTING.md](https://github.com/MagicQ-Project/MagicQ/blob/main/CONTRIBUTING.md); changes
are recorded in [CHANGELOG.md](https://github.com/MagicQ-Project/MagicQ/blob/main/CHANGELOG.md).

## License

MagicQ is released under the
[MIT License](https://github.com/MagicQ-Project/MagicQ/blob/main/LICENSE). The vendored,
unmodified Eigen 5.0.1 headers keep their own licenses: Eigen is primarily MPL-2.0, and some
files carry Apache-2.0, BSD or other permissive notices. The Python extension also links
nanobind (BSD-3-Clause) statically, with the MIT-licensed robin-map inside it. The license
expression of the Python distributions is therefore
`MIT AND MPL-2.0 AND Apache-2.0 AND BSD-3-Clause AND LicenseRef-Eigen-File-Notices`, and every
distribution carries the license texts and notices it refers to. The Windows wheels also
contain the Microsoft Visual C++ runtime `msvcp140.dll`. See the
[third-party notes](https://github.com/MagicQ-Project/MagicQ/blob/main/third_party/README.md),
`third_party/eigen/COPYING.*` and `third_party/licenses`.
