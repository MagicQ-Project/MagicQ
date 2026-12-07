# MagicQ

MagicQ is a C++17 library for quantum magic on CPUs. Prepare a state or noisy circuit, evolve a spin chain, and measure pure- or mixed-state nonstabilizerness. All simulation and resource algorithms run in C++. Python scripts run the external comparisons and summarize the archived measurements.

## Quick Start

Get the v0 software release and build it with a C++17 compiler and CMake 3.15 or later.

```sh
git clone --branch v0 --depth 1 https://github.com/MagicQ-Project/MagicQ.git
cd MagicQ
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 4
(cd build && ctest --output-on-failure)
./build/magicq_lesson_first
```

A T gate applied to the plus state gives `M2 = 0.415037` bits. Under 20% local depolarization its log robustness remains positive (0.178072 bits) while its second-order witness becomes negative (−0.127706 bits). Inspect the [complete program](examples/tutorials/first.cpp). Eigen 5.0.1 is vendored. The C++ build and examples run offline.

## Library Use

For your own CMake project, install the library and link the exported target:

```sh
cmake --install build --prefix "$PWD/install"
cmake -S tests/consumer -B build-consumer -DCMAKE_PREFIX_PATH="$PWD/install"
cmake --build build-consumer
./build-consumer/first_magic
```

See the [consumer CMake file](tests/consumer/CMakeLists.txt). Include [magicq.hpp](include/magicq/magicq.hpp) for the full API, or choose a topic header. Each public header compiles independently.

| Topic | Public interface | Implementation |
| --- | --- | --- |
| State preparation and noise | [states.hpp](include/magicq/states.hpp) | [states](src/states/) |
| Gates and circuits | [circuits.hpp](include/magicq/circuits.hpp) | [circuits](src/circuits/) |
| Pauli transforms and magic measures | [magic.hpp](include/magicq/magic.hpp) | [magic](src/magic/) |
| MPS, MPO and DMRG | [tensor_networks.hpp](include/magicq/tensor_networks.hpp) | [tensor_networks](src/tensor_networks/) |
| Ising and replica models | [models.hpp](include/magicq/models.hpp) | [models](src/models/) |
| CPU worker tuning | [parallel.hpp](include/magicq/parallel.hpp) | [parallel](src/parallel/) |

The standard build includes [tutorials](examples/tutorials/), [many-body applications](applications/), and [CPU benchmarks](benchmarks/). Set `MAGICQ_EXAMPLES`, `MAGICQ_APPLICATIONS`, or `MAGICQ_BENCHMARKS` to `OFF` at configure time to omit those executables. The core library remains available in each configuration.

Three limits matter in practice. `robustness` uses the Bloch-vector expression for one qubit and a linear program with residual and duality-gap checks for two or three qubits. A density MPO is positive by construction when built from MPS or one-qubit density matrices and evolved without truncation; after a gate that discards more than 1e-24 of weight its positivity is checked densely, which works up to eight sites, and a longer chain throws and is left unchanged. The dense kernels accept a worker count; `threads = 0` keeps registers of up to eight qubits on one worker and never exceeds the hardware, the affinity mask or the Slurm allocation. This rule is a guard, not an optimum: `tune_threads` times the actual call.

## Worked Examples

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

The data guide identifies the units, ensembles, measurements and batch commands behind these calculations. CTest runs the C++ lessons. The applications use the installed public API. [Data guide](applications/README.md) · [C++ lessons](examples/tutorials) · [Applications](applications) · [Software citation](CITATION.cff) · [License](LICENSE) · [Eigen notices](third_party/README.md).
