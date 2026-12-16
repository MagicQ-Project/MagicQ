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
[![arXiv paper](https://img.shields.io/badge/arXiv-2612.20433-b31b1b.svg)](https://arxiv.org/abs/2612.20433)

<p align="center"><strong>Quantum magic on your CPU</strong><br>
<a href="https://magicq-project.github.io/MagicQ/en/quickstart.html">Quickstart</a> ·
<a href="https://magicq-project.github.io/MagicQ/zh/index.html">中文文档</a> ·
<a href="https://magicq-project.github.io/MagicQ/api/python.html">Python API</a> ·
<a href="https://magicq-project.github.io/MagicQ/api/cpp/index.html">C++ API</a> ·
<a href="#citation">Cite</a></p>

MagicQ measures nonstabilizerness in pure and mixed many-body states. Start with a noisy qubit in Python, then follow the same resource through a spin chain or a two-dimensional lattice. The calculations run in C++17. No GPU is required.

## Try a noisy T state

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MagicQ-Project/MagicQ/blob/main/python/examples/noisy_magic.ipynb)

```bash
python -m pip install --upgrade magicq
```

```python
import magicq as mq

psi = mq.State.plus(1)
mq.Circuit(1).t(0).apply(psi)
rho = mq.Density.pure(psi)
rho.depolarize(0, 0.2)
print(f"Pure-state M2    {mq.moments(psi).sre2:.6f}")
print(f"Noisy witness    {mq.moments(rho).witness2:.6f}")
print(f"Noisy robustness {mq.robustness(rho):.6f}")
```

```text
Pure-state M2    0.415037
Noisy witness    -0.127706
Noisy robustness 1.131371
```

The witness has gone negative, yet the noisy qubit still has magic. Robustness above one certifies it. [Sweep the noise strength](https://github.com/MagicQ-Project/MagicQ/blob/main/python/examples/noisy_t_state.py) to see where the two diagnostics part ways.

## Choose a calculation

| Question | Starting point | Availability |
|---|---|---|
| Does noise erase magic? | [Mixed-state witnesses and robustness](python/examples/noisy_t_state.py) | PyPI |
| How much magic is in a ground state? | [Ising chain](python/examples/ising_chain.py) | PyPI |
| How does a subsystem evolve? | [TEBD and TDVP](python/examples/tensor_dynamics.py) | PyPI ≥ 0.2.0 |
| Can I stay in one charge sector? | [U(1) DMRG and TDVP](python/examples/sector_cell.py) | PyPI ≥ 0.2.0 |
| Can I simulate a finite grid? | [PEPS dynamics](python/examples/charge_grid.py) | PyPI ≥ 0.2.0 |
| How do I measure an infinite lattice? | [Complex multi-site CTMRG](python/examples/infinite.py) | PyPI ≥ 0.2.0 |
| Can neighbouring sites have different dimensions? | [Qubit–qutrit Full Update](python/examples/qudit.py) | PyPI ≥ 0.2.0 |

**Dense calculations.** The XOR–FWHT kernel pairs Hermitian entries and streams Pauli moments. You can compute a fourth moment without storing the full Pauli spectrum. The exact calculation still grows exponentially with qubit count. Reuse a validated `Density` for repeated measurements.

**Tensor networks.** Use a matrix product state for long chains and a density MPO for mixed subsystems. On a periodic grid, `ctmrg_all` shares one environment across the cell. Check both the corner residual and the change with boundary dimension. [Read the CPU measurements and limitations](benchmarks/INFINITE.md).

## Build from source

[MagicQ 0.2.0](https://github.com/MagicQ-Project/MagicQ/releases/tag/v0.2.0) includes all the examples above. To build the same version locally, use a fresh environment with a C++17 compiler.

```bash
git clone --branch v0.2.0 https://github.com/MagicQ-Project/MagicQ.git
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

Use `find_package(MagicQ CONFIG REQUIRED)` and link `MagicQ::magicq`. See the [complete consumer project](tests/consumer) and [installation guide](https://magicq-project.github.io/MagicQ/en/install.html).

</details>

## Learn and reproduce

* [18 guided examples](https://magicq-project.github.io/MagicQ/en/tutorials/index.html) introduce states, gates, resource measures and tensor networks.
* [Physics guide](https://magicq-project.github.io/MagicQ/en/physics.html) connects the [paper](https://arxiv.org/abs/2612.20433) to [runnable applications](applications) and [reference data](applications/data).
* [CPU guide](https://magicq-project.github.io/MagicQ/en/performance.html) covers timing protocols and their limits.

## Citation

Please cite [the MagicQ paper](https://arxiv.org/abs/2612.20433) and record the software tag or commit you used.

```bibtex
@misc{li2026magicqclibrarystudying,
      title={MagicQ: a C++ library for studying quantum magic in pure and mixed many-body states},
      author={Han-Ze Li and Xianquan Yan and Yu-Jun Zhao and Yi-Rui Zhang and Shuo Liu and Ching Hua Lee and Jian-Xin Zhong},
      year={2026},
      eprint={2612.20433},
      archivePrefix={arXiv},
      primaryClass={quant-ph},
      url={https://arxiv.org/abs/2612.20433},
}
```

[Official BibTeX](https://arxiv.org/bibtex/2612.20433) · [Citation metadata](CITATION.cff)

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
