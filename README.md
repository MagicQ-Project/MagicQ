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
[![arXiv paper](https://img.shields.io/badge/arXiv-2612.20433v2-b31b1b.svg)](https://arxiv.org/abs/2612.20433)

<p align="center">
  <strong>Quantum magic, from a single qubit to many-body systems</strong><br>
  <a href="https://magicq-project.github.io/MagicQ/en/quickstart.html">Quickstart</a> ·
  <a href="https://magicq-project.github.io/MagicQ/en/gallery.html">Gallery</a> ·
  <a href="https://magicq-project.github.io/MagicQ/en/benchmarks.html">Benchmarks</a> ·
  <a href="https://magicq-project.github.io/MagicQ/api/python.html">Python API</a> ·
  <a href="https://magicq-project.github.io/MagicQ/api/cpp/index.html">C++ API</a> ·
  <a href="https://magicq-project.github.io/MagicQ/zh/">中文文档</a>
</p>

**MagicQ** measures nonstabilizerness in pure and mixed quantum states. Build
a noisy circuit, prepare a spin chain or follow a subsystem through a quench.
The default Python package runs on a **CPU** with a C++17 core and NumPy.
Optional CUDA kernels handle large contractions. PyTorch tracks derivatives
through measurements and finite tensor-network calculations.

## Start on a CPU

```bash
python -m pip install --upgrade magicq
```

```python
import magicq as mq

psi = mq.State.plus(1)
mq.Circuit(1).t(0).apply(psi)
rho = mq.Density.pure(psi)
rho.depolarize(0, 0.2)
print(mq.moments(psi).sre2)    #  0.415037...
print(mq.moments(rho).witness2)  # -0.127706...
print(mq.robustness(rho))      #  1.131371...
```

The noisy qubit still has magic. Its robustness exceeds one even though
the witness is negative. A positive witness certifies magic, while a
nonpositive result leaves the question open.

[![Open the noise experiment in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MagicQ-Project/MagicQ/blob/v0.7.0/python/examples/gallery/noise.ipynb)

[![Magic diagnostics along a depolarizing noise path](https://raw.githubusercontent.com/MagicQ-Project/MagicQ/v0.7.0/docs/_static/gallery/noise.png)](https://colab.research.google.com/github/MagicQ-Project/MagicQ/blob/v0.7.0/python/examples/gallery/noise.ipynb)

## Where the magic survives

The **0.8.0 development version** can evaluate every subsystem of a dense
state in a single pass over the Pauli strings. For a chain stored as a
density MPO, it can scan contiguous intervals without forming the full
density matrix. To try these CPU features, run `python -m pip install .`
from this checkout with a C++17 compiler and Python development headers.

```python
import magicq as mq

psi = mq.State.zero(2)
mq.Circuit(2).h(0).t(0).cnot(0, 1).apply(psi)
table = mq.support_moments(psi)
for p in (0.0, 0.1, 0.2):
    pair = table.region(0b11, [p, p])
    print(p, round(pair.purity, 5), round(pair.witness2, 5))
```

Here the two probabilities describe independent local depolarization after
the last gate. Each new noise setting reuses the same table. If more gates
follow a noise channel, evolve the state through those gates before measuring.
For every mask call `table.moments([p, p])`. On NVIDIA devices,
`magicq.gpu.support_moments` builds the table from a complex128 CuPy
array and returns the results of `.moments()` on the same device.

- [Try the two-qubit notebook](python/examples/gallery/placement.ipynb) to
  see how equal purities can conceal different magic.
- [Run a spin-chain comparison](applications/noise_placement/README.md)
  to check local witnesses against exact stabilizer tests on short blocks.
- [Inspect the benchmark data](benchmarks/data/regions/README.md) to see
  how the costs change with subsystem size and MPO bond dimension.

## From a Hamiltonian to a local measurement

```python
import magicq as mq

model = mq.models.xxz(8, delta=1.0)
run = mq.dmrg(model, chi=16, device="auto")
print(round(run.energy, 6))         # -3.374933
print(round(run.entanglement(), 6)) #  0.659277 bits across the central cut
print(round(run.magic(), 6))        # -2.336517 for the middle pair
```

Here `auto` uses native C++ on the CPU. Use `device="cuda"` to request
an NVIDIA GPU. For differentiable input, pass a PyTorch tensor as
`delta` and `auto` follows the tensor. The [model guide](https://magicq-project.github.io/MagicQ/en/frontend.html)
explains truncation, precision and how to choose sites. Check more than
one bond cap before interpreting a calculation.

## Reproducible experiments

Each link opens an executable notebook in Colab. The examples run on CPU.

| Experiment | What to look for |
|---|---|
| [Noise placement](python/examples/gallery/placement.ipynb) | Which measurements distinguish two noisy states with the same purity |
| [Noisy magic](https://colab.research.google.com/github/MagicQ-Project/MagicQ/blob/v0.7.0/python/examples/gallery/noise.ipynb) | Where a mixed-state witness stops detecting magic |
| [Magic Mpemba effect](https://colab.research.google.com/github/MagicQ-Project/MagicQ/blob/v0.7.0/python/examples/gallery/mpemba.ipynb) | Relaxation from different initial states in a finite system |
| [Quantum criticality](https://colab.research.google.com/github/MagicQ-Project/MagicQ/blob/v0.7.0/python/examples/gallery/criticality.ipynb) | Ground-state properties across an Ising field sweep |
| [Spreading](https://colab.research.google.com/github/MagicQ-Project/MagicQ/blob/v0.7.0/python/examples/gallery/spreading.ipynb) | Local measurements during spin-chain evolution |
| [Magic spreading in random circuits](https://colab.research.google.com/github/MagicQ-Project/MagicQ/blob/main/applications/haar.ipynb) | Track saturation in Haar-random circuits up to 1,024 qubits with [interactive data](https://magicq-project.github.io/MagicQ/en/gallery.html#en-haar) |
| [Differentiable magic](https://colab.research.google.com/github/MagicQ-Project/MagicQ/blob/v0.7.0/python/examples/gallery/gradients.ipynb) | Check the sensitivity of a quantum resource to a control parameter |

[![Spin-chain criticality](https://raw.githubusercontent.com/MagicQ-Project/MagicQ/v0.7.0/docs/_static/gallery/criticality.png)](https://colab.research.google.com/github/MagicQ-Project/MagicQ/blob/v0.7.0/python/examples/gallery/criticality.ipynb)

## Choose a calculation

| Task | Starting point |
|---|---|
| Exact Pauli moments, stabilizer Rényi entropy | [Streamed XOR–FWHT on CPU](https://magicq-project.github.io/MagicQ/en/quickstart.html) |
| Mixed-state witnesses, robustness and Bell magic | [Python reference](https://magicq-project.github.io/MagicQ/api/python.html) |
| Noisy circuits and batches | [Hardware guide](https://magicq-project.github.io/MagicQ/en/accelerated.html) |
| DMRG, TEBD, TDVP and charge sectors | [Spin chains](https://github.com/MagicQ-Project/MagicQ/blob/v0.7.0/python/examples/sector_cell.py) |
| PEPS, periodic iPEPS, CTMRG and Full Update | [Mixed local dimensions](https://github.com/MagicQ-Project/MagicQ/blob/v0.7.0/python/examples/qudit.py) |
| PyTorch derivatives of ground states and quenches | [Differentiable sweeps](https://github.com/MagicQ-Project/MagicQ/blob/v0.7.0/docs/TORCH_SWEEPS.md) |
| Restarting an evolution or importing a TeNPy state | [Checkpoints](https://github.com/MagicQ-Project/MagicQ/blob/v0.7.0/docs/WORKFLOWS.md) |

Dense Pauli calculations grow exponentially. For a long chain use an MPS and
measure a small reduced state, or sample the chain with controlled uncertainty.
[18 tutorials](https://magicq-project.github.io/MagicQ/en/tutorials/index.html) cover the basics.
[Applications](https://magicq-project.github.io/MagicQ/en/physics.html) connect the algorithms to research results.

## Optional acceleration

Choose a CuPy build matching your CUDA installation. Install only one of
`magicq[cuda12]` or `magicq[cuda13]`. For gradients, install PyTorch for the
desired device. Run `python -c "import magicq as mq; print(mq.diagnostics())"`
to check what your Python environment sees.

[GPU notebook](https://colab.research.google.com/github/MagicQ-Project/MagicQ/blob/v0.7.0/python/examples/accelerated.ipynb)
· [Installation](https://magicq-project.github.io/MagicQ/en/install.html) · [Measured performance](https://magicq-project.github.io/MagicQ/en/benchmarks.html)

The [A100 experiments](https://github.com/MagicQ-Project/MagicQ/blob/v0.7.0/benchmarks/SWEEPS.md) check all neighboring pairs
on 96- and 128-site chains. A separate 22-site benchmark reaches Schmidt rank
2,048 on one cut. Two independent CUDA hosts passed a distributed Pauli check.
Single-host multi-GPU scaling and physical ROCm execution remain unverified.
Metal support covers selected PyTorch operations.

## Build from source

[MagicQ 0.7.0](https://github.com/MagicQ-Project/MagicQ/releases/tag/v0.7.0) requires a C++17 compiler, CMake and Python development headers to build locally.

```bash
git clone --branch v0.7.0 https://github.com/MagicQ-Project/MagicQ.git
cd MagicQ
python -m pip install .
python python/examples/qudit.py
```

<details>
<summary><strong>C++17 with CMake</strong></summary>

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j 4
ctest --test-dir build -C Release --output-on-failure
cmake --install build --config Release --prefix "$PWD/install"
```

```cpp
#include <iostream>
#include <magicq/magicq.hpp>
int main() {
    auto psi = magicq::State::plus(1);
    magicq::Circuit(1).t(0).apply(psi);
    std::cout << magicq::moments(psi).sre2 << '\n';
}
```

Use `find_package(MagicQ CONFIG REQUIRED)` and link `MagicQ::magicq`. See the [complete consumer project](https://github.com/MagicQ-Project/MagicQ/tree/v0.7.0/tests/consumer) and [installation guide](https://magicq-project.github.io/MagicQ/en/install.html).

</details>

## Citation

Please cite [MagicQ: a high-performance library for studying quantum magic in pure and mixed many-body states](https://arxiv.org/abs/2612.20433) (arXiv:2612.20433v2) and report the software tag or commit you used.

```bibtex
@misc{Li2026MagicQ,
  title = {{MagicQ}: a high-performance library for studying quantum magic in pure and mixed many-body states},
  author = {Han-Ze Li and Xianquan Yan and Yu-Jun Zhao and Yi-Rui Zhang and Shuo Liu and Ching Hua Lee and Jian-Xin Zhong},
  year = {2026},
  eprint = {2612.20433v2},
  archivePrefix = {arXiv},
  primaryClass = {quant-ph},
  doi = {10.48550/arXiv.2612.20433},
  url = {https://arxiv.org/abs/2612.20433}
}
```

[BibTeX](https://raw.githubusercontent.com/MagicQ-Project/MagicQ/main/CITATION.bib) · [Citation metadata](CITATION.cff)

For the XOR–FWHT algorithm, also cite the [Physical Review Research article](https://doi.org/10.1103/f7ss-6tl1).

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
