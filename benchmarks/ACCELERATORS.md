# MagicQ 0.4 accelerator measurements

Use the task and accuracy columns when choosing a backend. These are local preview builds,
measured on one [Google Colab NVIDIA L4](data/l4_04/) and an [Apple M4](data/m4_04/).
Results depend on the hardware, precision, problem size and convergence criterion.
The [Colab host](data/l4_04/host.txt) exposed 12 logical CPUs on an Intel Xeon
at 2.20 GHz with affinity 0–11. For DMRG the benchmark requested two threads
through OpenMP, BLAS, quimb and Numba environment variables. It did not pin
individual workers to cores. GPU and CPU results on this host describe
different hardware choices.

## Ground states

The open spin-1/2 Heisenberg chain starts in the same Néel product state in each solver.
The table gives median wall times in seconds after one warmup and three timed runs.
The scripts alternate order, include state transfers, and check the final energy by
contracting each output state. The bond cap, discarded-weight cutoff of 1e-12,
local tolerance of 1e-10 and Krylov dimension of 32 are shared. Initial jitter is zero.
A sweep is one pass in each direction. The CPU runs request two threads.
The last column is the maximum inter-solver energy spread, including warmup.

| MagicQ sweep backend | Sites | Bond cap | Sweeps | Sweep backend | Native C++ CPU | quimb CPU | Energy spread |
|---|---:|---:|---:|---:|---:|---:|---:|
| CUDA 12.9 on L4 | 24 | 32 | 4 | 1.409 | 3.576 | 2.204 | 2e-14 |
| NumPy on M4 | 32 | 64 | 5 | 1.759 | 3.661 | 3.419 | 1.9e-13 |

[quimb DMRG2](https://quimb.readthedocs.io/en/latest/autoapi/quimb/tensor/tn1d/dmrg/index.html)
uses CPU arrays in this experiment. The first row compares three ways of solving the
problem on the Colab host. Only the lattice comparison below places both libraries
on the same GPU. The native C++ solver is slower than quimb in both examples.
Inspect the [L4 samples](data/l4_04/final_peer12.jsonl) and
[M4 samples](data/m4_04/final_peer32.jsonl) for actual sweep counts.

### First call and variability

In a [separate process](data/l4_04/cold12.jsonl) with empty CuPy and CUDA
kernel caches, the first MagicQ CUDA solve took 4.900 s and the next took
1.435 s. The first call includes runtime initialization and just-in-time
compilation. It cannot isolate the contribution of NVRTC. For a single
small problem the startup cost can outweigh the benefit of a GPU.
The three warm L4 observations in the table ranged from 1.409 to 1.437 s.
The corresponding TDVP range was 1.334 to 1.351 s.

### Kernel selection

[Initial CUDA sweeps](data/l4_04/dmrg_peer12.jsonl) took 3.405 s.
[Fusing two reorthogonalization passes](data/l4_04/fused_peer12.jsonl)
reduced this to 1.820 s. The solver measures the corrected residual directly
before normalization. It stops on breakdown of the Krylov recurrence.
[Prepacking every projected operator](data/l4_04/flat12.jsonl) took 1.377 s
on this small chain. The [shape sweep](data/l4_04/matvec12.jsonl) shows the
tradeoff. With 32 by 32 local matrices, packing saved time. At 256 by 256
the batched contractions won. The delivered solver packs local centers with
33 through 2048 elements and axes no longer than 64. This is a conservative
dispatch rule derived from a single device. The measurements above were
collected in separate runs during development. Use
`--no-fusion` to disable CUDA reorthogonalization in the current solver.

## Dynamics

On the [24-site XXZ quench](data/l4_04/final_tdvp12.jsonl), three two-site
TDVP steps at dt = 0.05 took **1.346 s on the L4** and
11.373 s in MagicQ C++ on the Colab CPU. Both start from the same
CPU MPS with bond cap 32. The anisotropy changes from 1 to 0.5. Across all
runs the final energy difference was at most 5.33e-14 and the largest
absolute deviation of overlap squared from unity was 8.44e-15.

The [64-site](data/l4_04/final_chain12.jsonl) and
[96-site](data/l4_04/xx96.jsonl) tests use the exact open XX energy from the occupied negative
one-particle levels $\cos(\pi k/(N+1))$ at half filling. After DMRG each test
changes the anisotropy to 0.7, takes forward steps with dt = 0.05, then
takes the same number backwards. The final column is the overlap squared
with the initial MPS. A good echo can coexist with a time discretization
error. These runs check accuracy, with no speed comparison.

| Sites | Peak DMRG bond | Sweeps | Steps each way | Energy error | Max leg drift | Echo |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 96 | 6 | 3 | 1.01e-09 | 1.03e-10 | 0.999999999876 |
| 96 | 128 | 7 | 4 | 1.6e-09 | 7.43e-10 | 0.999999999605 |

## Infinite lattices

[MagicQ with CuPy](data/l4_04/final_ctm13.json) and
[YASTN with PyTorch](https://github.com/yastn/yastn/tree/0d44f18ea8f5f04cd6fd88fda25e2fd70ddf4c11)
use the **same L4** and complex128 random 2 by 2 cells (seed 42).
MagicQ contracts the double layer in a Hermitian basis. Every timed call starts
with a new environment and includes transfers and the twelve one-site Pauli
means. Times are medians in seconds. The ratio divides YASTN time by MagicQ time.
The two discrepancy columns compare MagicQ GPU Pauli means to the respective
implementations. The final column tracks the MagicQ corner spectra.

| D | Rank | Sweeps | MagicQ | YASTN | Ratio | vs YASTN | vs C++ | Residual |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 8 | 4 | 0.2192 | 6.613 | 30.17 | 0.000324 | 3.66e-15 | 0.0245 |
| 3 | 48 | 3 | 1.396 | 5.37 | 3.85 | 4.81e-05 | 2.16e-15 | 0.0499 |
| 3 | 24 | 24 | 7.299 | 49.71 | 6.81 | 7.61e-05 | 9.99e-16 | 4.41e-14 |

The first two rows have three timed repeats. The [24-sweep run](data/l4_04/long_ctm13.txt)
has two timed repeats from the earlier non-batched corner diagnostic.
Every method warms up once. These are fixed-work comparisons. The short runs
have appreciable residuals. The longer run reaches a small spectral change,
yet different finite-rank projectors and sweep orders give different observables.
An [extra iteration on CPU](data/m4_04/tail24.json) changed each method's
Pauli means by less than 4e-13 while the discrepancy between methods persisted.
A time-to-equal-accuracy claim would require a rank study against a common reference.

For the three-sweep target, the individual wall times spanned 1.395–1.397 s
for MagicQ and 5.326–5.427 s for YASTN. At D = 2 and rank 8 the native
C++ CPU took about 0.020 s, compared with 0.219 s on the GPU.

### Exact plaquette check

The independent [plaquette benchmark](gpu_plaquette.py) sets the boundary
bonds of a complex two-by-two cell to dimension one. Internal bonds have
dimension two. The infinite lattice factorizes into entangled four-spin
plaquettes. Contracting just four tensors gives a 16-component wavefunction.
Its partial traces give all twelve Pauli means without an environment solver.
The table shows the largest absolute errors on the [same L4](data/l4_04/plaquette.jsonl).

| Rank cap | MagicQ vs exact | YASTN vs exact | Between solvers |
|---:|---:|---:|---:|
| 1 | 0.484 | 0.227 | 0.602 |
| 2 | 0.361 | 0.137 | 0.279 |
| 4 | 6.38e-16 | 5e-16 | 7.41e-16 |

At rank four the full doubled bond fits. Increasing the cap to eight
and sixteen leaves the answers unchanged. A [CPU run](data/m4_04/plaquette.jsonl)
checks the same limit. This control tests complex phases and index order.
An interacting infinite lattice with nontrivial boundary bonds can still
require a much larger environment.

## Gradients

On 128 sites with bond 128 the objective is the order-two mixed-state
witness on sites 42 and 85. The wall time includes the forward and backward
passes. Absolute errors compare to C++ double precision and a central difference
in the gate angle. The two devices use different precisions.

| Device | Tensor type | Median ms | Value error | Gradient error |
|---|---|---:|---:|---:|
| NVIDIA L4 | torch.complex128 | 217.24 | 1.78e-15 | 1.2e-10 |
| Apple M4 | torch.complex64 | 244.92 | 7.06e-07 | 4.91e-06 |

The [Metal step sweep](data/m4_04/mps_steps.jsonl) includes a rotated Bell pair
and a noisy pair. The [14-qubit Metal trial](data/m4_04/mps_n14.jsonl) checks
the pure-state entropy. In the [small-state measurements](data/m4_04/mps_large.jsonl),
the six-qubit mixed witness took 2.35 ms against 1.82 ms for a recursive
PyTorch reference. Both are implementations in this repository.
Autograd covers state amplitudes, gates, noise and one- or two-site MPS
contractions. Adaptive eigensolvers and CTMRG fixed points are outside this scope.

## Device coverage

The L4 ran [CUDA 12.9](data/l4_04/cu12.txt) in a private Python environment
with the matching CuPy wheel, local runtime, NVRTC and cuSOLVER. The native
Colab environment ran CUDA 13.0. The driver was 580.82.07. See the installed
wheel checks for [CUDA 12](data/l4_04/final12.log), [CUDA 13](data/l4_04/final13.log)
and [Metal](data/m4_04/metal.log). The [notebook outputs](data/l4_04/example13.txt)
come from the final Linux build. CuPy supports installing runtime components in
an [isolated environment](https://docs.cupy.dev/en/stable/install.html).

The [18-qubit known answer](data/l4_04/known12.txt) was checked against a product
of stabilizer and T states. The [partition checks](data/l4_04/multi12.jsonl)
cover pure inputs through 17 qubits, densities through 12 and 65-sample batches.
The largest absolute difference from a resident single-device transform was
2.66e-15. Unequal row ranges were also reduced on one card.
The runtime exposed only one GPU. No physical scaling or ROCm throughput was measured.

| Installed package test | Passed | Skipped |
|---|---:|---:|
| CUDA 12.9, Linux CPython 3.13 | 221 | 13 |
| CUDA 13.0 with PyTorch, Linux CPython 3.13 | 285 | 11 |
| [CPU](data/m4_04/host.log), macOS CPython 3.14 | 193 | 41 |
| Metal with PyTorch, macOS CPython 3.14 | 254 | 42 |

The suites overlap. Counts are per environment. Each log lists the hardware
and optional dependency skips. A [fresh installation](data/m4_04/cpu_only.txt)
with only NumPy and MagicQ evaluated the T-state entropy on CPU without
installing accelerator packages. An explicit request for an unavailable
GPU raises an error.

## Reproduction

Install the checkout, pytest and the matching CuPy build. Install a compatible
PyTorch build for gradients and the lattice peer. The DMRG comparison uses
quimb 1.16.0. Put the pinned YASTN checkout on PYTHONPATH for lattice peer runs.
Run each hardware check in its matching environment. The CUDA 12 process
used CuPy 14.0.1 with the CUDA components installed in the virtual environment.
Use CUDA 13 with PyTorch for the two lattice comparisons and the CUDA
gradient experiment. Metal requires an Apple device.

```sh
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
python benchmarks/verify_accelerator.py cuda12
python benchmarks/verify_accelerator.py cuda13 --torch
python benchmarks/verify_accelerator.py metal
python benchmarks/gpu_peer.py --sites 24 --bond 32 --sweeps 4 --repeat 3 --threads 2
python benchmarks/gpu_peer.py --backend numpy --sites 32 --bond 64 --sweeps 5 --repeat 3 --threads 2
python benchmarks/gpu_sweeps.py --sites 24 --bond 32 --sweeps 5 --steps 3 --repeat 3
CUPY_CACHE_DIR=$(mktemp -d) CUDA_CACHE_PATH=$(mktemp -d) python benchmarks/gpu_peer.py --repeat 1
python benchmarks/gpu_matvec.py
python benchmarks/gpu_chain.py --sites 64 --bond 96
python benchmarks/gpu_chain.py --sites 96 --bond 128 --steps 4 --sweeps 8
python benchmarks/gpu_plaquette.py --backend cuda
python benchmarks/gpu_ctm.py --peer --chi 48 --sweeps 3 --repeats 3
python benchmarks/gpu_ctm.py --peer --chi 24 --sweeps 24 --repeats 2 --check-tail
python benchmarks/torch_grad.py --device cuda --double --chain-sites 128 --chain-bonds 32 64 128 --repeats 5
python benchmarks/torch_grad.py --device mps --step-sweep
python benchmarks/gpu_validation.py
python benchmarks/gpu_multi.py --qubits 13 16 17 --repeat 5
```
