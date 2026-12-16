# Accuracy and resource use

For the 0.7.0 preview, see [GPU DMRG](SWEEPS.md) for complete rank-2048
sweeps and matched spin-chain runs.

For the 0.6.0 checkout, see [large-bond results](BONDS.md) for verified
Schmidt ranks, GPU workspace, matched DMRG tests and differentiable contractions.

The measurements below cover the MagicQ 0.5.0 preview. Choose a backend for a specific
observable, target error and system size. On the 48-site XX problem the
NumPy path on the Colab host finished before the L4 GPU for both solvers.
On the rotated square lattice both CTMRG implementations met the local
accuracy target on the same L4, with substantially different timings.

## Solver comparisons

Times in the tables are seconds per solve. Each entry is the median at
the first passing setting on a predeclared ladder. The raw records include
the measured trials and settings that missed the target. No speed ratio
is inferred across different hardware. Models, source versions, truncation
controls and warmups matter when repeating these tests.

### Open XX chains

The [full protocol](../docs/ACCURACY_CHAIN.md) gives the analytic free-fermion
reference, the exact-diagonalization cross-check, commands and sample ranges.
Every nearest-neighbor reduced density must be within trace distance
$10^{-4}$ of the exact answer. DMRG must also meet $10^{-7}$ absolute
energy error per site. TDVP starts from the Néel state. These **forward**
timings include MPS export to the host. Each method has one warmup and
three timed solves per setting. CPUs were asked for two threads.

| Host | Calculation | Bond | MagicQ NumPy | MagicQ C++ | MagicQ CUDA | CPU peer |
|---|---|---:|---:|---:|---:|---:|
| [M4](data/m4_05/chain96_dmrg.jsonl) | DMRG, 96 sites | 48 | 9.175 | — | — | quimb 10.26 |
| [M4](data/m4_05/chain128_dmrg.jsonl) | DMRG, 128 sites | 64 | 33.43 | — | — | quimb 32.20 |
| [M4](data/m4_05/chain96_tdvp.jsonl) | TDVP, 96 sites, T=1 | 8 | 0.2236 | 0.4685 | — | TeNPy 3.024 |
| [M4](data/m4_05/chain24_t3.jsonl) | TDVP, 24 sites, T=3 | 32 | 0.5413 | 2.312 | — | TeNPy 2.904 |
| [Xeon + L4](data/l4_05/chain48.jsonl) | DMRG, 48 sites | 32 | 3.543 | — | 4.121 | quimb 5.666 |
| [Xeon + L4](data/l4_05/chain48.jsonl) | TDVP, 48 sites, T=1 | 8 | 0.4198 | — | 1.800 | TeNPy 8.865 |

At 128 sites both reached actual bond dimension 64 after six sweeps.
The worst absolute energy error per site was 1.36e-8 and the largest
two-spin trace distance was 2.02e-6. MagicQ took 3.85% longer than
quimb. The ordering changed from the 96-site trial, in which both
size and bond dimension were smaller.

A separate [instrumented run](data/m4_05/profile.json) of the large
NumPy solve spent 34.32 of 53.08 profiled seconds in 64,764 calls to the
local Hamiltonian action itself. SVD accounted for about 2.43 seconds.
The profiled run shared the machine with other work. Its time is excluded
from the comparison. Use [the profiler](profile_dmrg.py) to identify
bottlenecks on another CPU.

The two libraries on each CPU use the same Python environment. BLAS thread
limits are requests. The desktop and Colab host are shared. The NumPy
timings describe the array solver, separately from the native C++ backend.
For instance, [48-site native DMRG](data/m4_05/chain48.jsonl) took 2.140 s
on M4 while quimb took 1.633 s. Small dense decompositions, frequent
host synchronization and kernel launch overhead can dominate a GPU run.

### Infinite square lattice

The [CTMRG experiment](accuracy_ctm.py) uses a complex, periodic $2\times2$
PEPS with virtual dimension two. Each four-level physical index records
two classical spins, the spin at the site and its left neighbor. A distinct
seeded complex unitary rotates each sublattice. The physical density of
one site therefore probes a nontrivial nearest-neighbor correlation even
in zero field. It cannot certify arbitrary two-site quantum densities.

For the disordered square-lattice Ising model, write $u=\tanh(2K)$.
The [exact internal energy](https://doi.org/10.1103/PhysRev.65.117) gives
the nearest-neighbor spin correlation

$$
c(K)=\frac{1+(2/\pi)(2u^2-1)\,\mathrm{K}(4u^2(1-u^2))}{2u}.
$$

Here $\mathrm{K}$ takes the elliptic parameter. Before rotation the density
is diagonal with probabilities $(1+c,1-c,1-c,1+c)/4$. The largest of the
four one-site trace distances must be at most $10^{-6}$ in every trial.
The sweep count equals the rank cap. Each trial reconstructs the cell or
environment for the solver and copies the four resulting densities to the
host. Physical input preparation, imports and accuracy scoring are excluded.
The order alternates after one small warmup per solver. The two methods
use different projector and sweep conventions. Both use complex128 and
the same hardware. The peer is [YASTN at 0d44f18](https://github.com/yastn/yastn/tree/0d44f18ea8f5f04cd6fd88fda25e2fd70ddf4c11).

| Device | K | Rank | Trials | Max error, MagicQ / YASTN | MagicQ | YASTN | Sum of ladder medians, MagicQ / YASTN |
|---|---:|---:|---:|---:|---:|---:|---:|
| [M4 CPU](data/m4_05/ising028.jsonl) | 0.28 | 6 | 5 | 5.05e-7 / 5.05e-7 | 0.00578 | 0.1038 | 0.0104 / 0.2037 |
| [M4 CPU](data/m4_05/ising040.jsonl) | 0.40 | 24 | 3 | 6.68e-7 / 6.68e-7 | 0.1786 | 0.6842 | 0.2724 / 1.597 |
| [L4 CUDA](data/l4_05/ctm.jsonl) | 0.28 | 6 | 3 | 5.05e-7 / 5.05e-7 | 0.2844 | 9.325 | 0.557 / 18.76 |

On CPU both use NumPy. On GPU MagicQ uses CuPy and YASTN uses PyTorch.
Small ranks particularly reward low dispatch overhead. Extrapolation
to a critical model, another projector, or general large-bond PEPS is
unwarranted. The direct elliptic evaluation used for these two couplings
was subsequently rewritten using the complementary parameter for stability
near the transition.

### Differentiating the lattice response

The [response benchmark](accuracy_response.py) uses PyTorch complex128
for both libraries. A single scalar K controls all the virtual bonds.
The observable averages the rotated spin-pair product over all four sites.
The timer includes construction of the trainable tensors, environment
updates, four density contractions and the reverse pass. The independent
reference differentiates the elliptic integral by 96-point quadrature.
At K of 0.28, the correlation is 0.321466511 and its slope is 1.490762341.
Acceptance requires absolute errors no greater than $10^{-6}$ and
$10^{-5}$ respectively in all three trials. The rank ladder starts at
4 after a rank-2 warmup. YASTN uses its direct SVD option
(`use_qr=False`). In a preliminary CPU run QR on the rank-deficient copy
tensor returned a nonfinite slope, so those timings were discarded.

| Device | Rank | MagicQ | YASTN | Slope error, MagicQ / YASTN |
|---|---:|---:|---:|---:|
| [M4 CPU](data/m4_05/response.jsonl) | 8 | 0.04565 | 0.4459 | 3.47e-6 / 3.58e-6 |
| [T4 CUDA](data/t4_05/response.jsonl) | 8 | 0.5714 | 21.11 | 3.48e-6 / 3.58e-6 |

Peak PyTorch allocation on the T4 was 25.62 MiB for MagicQ and 38.86 MiB
for YASTN across the three accepted trials. These measurements apply to
a small structured cell with dense tensors. They leave symmetry-blocked
calculations and large-rank response performance untested.

## Differentiating magic

The [network test](network_grad.py) takes derivatives through the actual
finite sequence of sweeps. It uses a real loss, locally fixed retained ranks
and isolated local eigenpairs. None of these checks proves convergence of
an infinite-sweep derivative. See the [chain](../docs/TORCH_SWEEPS.md) and
[lattice](../docs/TORCH_CTM.md) guides for spectral gap and rank controls.

In the chain experiment we change the preparation anisotropy, final
anisotropy and time step. We differentiate the central pair's witness
through two DMRG sweeps and two TDVP steps with cap eight. The finite
differences repeat the full Torch calculation without gradient recording.
For the cell experiment, we perturb the real and imaginary parts of the
opposite site's tensor and use independent C++ contractions as the
reference. Both experiments use centered steps of $10^{-4},10^{-5},10^{-6}$.
The table gives the largest component error at the middle step.

| Hardware | Test | Max error | Median forward + backward |
|---|---|---:|---:|
| [M4 CPU](data/m4_05/grad128.jsonl) | 128-site chain | 2.26e-8 | 3.517 |
| [M4 CPU](data/m4_05/grad384.jsonl) | 384-site chain | 1.1e-07 | 10.77 |
| [L4](data/l4_05/gradchain.jsonl) | 24-site chain | 4.46e-9 | 3.285 |
| [T4](data/t4_05/gradchain.jsonl) | 8-site chain | 4.04e-9 | 0.836 |
| [M4 CPU](data/m4_05/gradcell.jsonl) | D=3, rank 24, five sweeps | 2.01e-10 | 0.253 |
| [L4](data/l4_05/gradcell.jsonl) | D=3, rank 24, five sweeps | 2.01e-10 | 7.951 |
| [L4](data/l4_05/checkpoint.jsonl) | Same with recomputation | 2.01e-10 | 15.78 |
| [T4](data/t4_05/gradcell.jsonl) | D=2, rank 8, three sweeps | 3.17e-11 | 0.280 |

On L4, activation recomputation reduced peak allocated PyTorch memory
from 245.6 to 86.5 MiB with identical gradients. It almost doubled wall
time. These allocator peaks exclude driver memory. L4 records retain
the last measured gradient and peak, plus all timing samples. The revised
runner also keeps each trial's gradient and peak and checks all components.
The first call excludes device setup. The [T4 device check](data/t4_05/torch.log)
compares a four-site quench and a complex cell to independent C++ values
and finite differences. Maximum derivative errors were $2.09\times10^{-10}$
and $2.27\times10^{-10}$.

At 12 qubits, the [T4 double-precision entropy gradient](data/t4_05/trace.jsonl)
took 212 ms versus 537 ms for an independent recursive Pauli decomposition
in PyTorch. This is an algorithm comparison within the same framework.
Both gradients were checked against a C++ directional difference.

## Large bond dimensions

The [stress test](large_mps.py) draws right-isometric complex128 MPS
tensors by QR decomposition and checks a filtered two-site state.
Each timed forward and backward call computes the local mixed-state
witness and gradients with respect to the rotation angle and every
MPS tensor. A separate C++ reduction and centered angle perturbation
check the value and derivative. The chain is already prepared at the
start of each timed call. These rows measure local contraction and
backpropagation. They do not measure a ground-state search at these
bond dimensions.

| Sites | Actual bond | Kept sites | T4 seconds | M4 CPU seconds | T4 peak GiB | Angle derivative error on T4 | T4 host total seconds |
|---:|---:|---|---:|---:|---:|---:|---:|
| 128 | 128 | 42, 85 | 0.2792 | [0.2836](data/m4_05/mps128.jsonl) | 0.331 | 1.2e-10 | 8.637 |
| 256 | 256 | 85, 170 | 4.109 | [3.948](data/m4_05/mps256.jsonl) | 2.590 | 1.58e-10 | 109.4 |
| 96 | 512 | 32, 64 | 10.45 | — | 3.590 | 1.47e-10 | 284.9 |

The [T4 record](data/t4_05/stress.jsonl) includes all three timed calls.
The total includes drawing tensors, the C++ reference, validation,
warmup and all three measured calls. Peak is PyTorch's maximum allocated
GPU memory over this entire test case. The M4 CPU measurements request
two threads. The T4 host and M4 use separate machines and PyTorch
versions. The timings are close enough that a blanket device
recommendation would be unreliable. In particular, moving a 256-site
input to the GPU solely for this measurement provided no clear advantage.

## Cross-device checks

### Concurrent parameter scan

An M4 running Metal and a Tesla T4 running CUDA split 8,192 angles by
index parity. For each angle the ten equal equatorial qubits undergo a
reversible XOR circuit. The Clifford permutation preserves the stabilizer
entropy. Its exact value is $-10\log_2 f$ with
$f=1-\sin^2(2\theta)/4$. The exact slope is $5\sin(4\theta)/(f\ln 2)$.
Both workers used complex64 and returned every value and autodiff slope.
We required absolute errors below $3\times10^{-5}$ and $3\times10^{-4}$.

| Worker | Angles | Max entropy error | Max slope error | Full 8,192-point baseline |
|---|---:|---:|---:|---:|
| [M4 Metal](data/m4_05/m4scan.json) | 4,096 | 1.79e-6 | 2.52e-4 | [82.02 s](data/m4_05/m4full.json) |
| [T4 CUDA](data/t4_05/t4scan.json) | 4,096 | 1.59e-6 | 4.31e-6 | [40.88 s](data/t4_05/t4full.json) |

The measured interval from the earlier start to the later finish was
39.22 s with [20.97 s of overlap](data/t4_05/scan_summary.json).
Of the 8,192 synchronized completions, 2,078 Metal and 4,096 CUDA
samples fell inside that overlap. Wall clocks can differ across hosts.
The ratio of T4 time to the combined window was only 1.04. This single
trial excludes allocation, warmup, transport and final merge. The T4
baseline used a separate allocation of the same model. The result
establishes coverage and numerical agreement for independent tasks.
It gives no reliable evidence of net speedup after communication.

### One transform on two devices

An [L4](data/l4_05/rank0.json) and a [T4](data/t4_05/rank1.json) evaluated
the two complementary halves of the XOR rows of one 18-qubit input.
The two sessions ran sequentially. Their [merged result](data/t4_05/merged.json)
agrees with the L4 full transform in entropy. The normalized fourth
moment was 1.52586e-5, with a relative difference of 1.11e-16 (one ULP).
The largest absolute fourth-weight bin discrepancy was 3.18e-21,
or 8.33e-16 relative to the largest bin. The worst individual bin
differed by 18 ULPs. Only unnormalized sums cross the reduction boundary.

### Hardware coverage

[CUDA 13 on L4](data/l4_05/torch.log) passed 311 tests with 8 skipped.
[CUDA 13 on T4](data/t4_05/torch.log) passed 308 with 11 skipped, including
three optional TeNPy tests. [The M4 environment](data/m4_05/metal.log)
passed 270 with 45 skipped. Many shared tests exercise CPU code in each
environment. The previews have no single-host, simultaneous dual-CUDA
result and no physical ROCm result. No inference about peer-to-peer
access, interconnect scaling or AMD performance follows from these checks.

## Reproduction

Use the source checkout for these commands. Install MagicQ, SciPy, pytest
and a device-compatible PyTorch. Install the pinned YASTN checkout
or add it to PYTHONPATH. GPU forward tests also require the corresponding
CuPy build. Use the [chain guide](../docs/ACCURACY_CHAIN.md) for quimb
and TeNPy. The archived records can be audited offline with just NumPy
and the preview installed.

```sh
python benchmarks/check_accuracy.py
export OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
python benchmarks/profile_dmrg.py
python benchmarks/accuracy_ctm.py --repeat 5
python benchmarks/accuracy_ctm.py --coupling 0.40 --ranks 4 8 12 16 24 32 40
python benchmarks/accuracy_ctm.py --backend cuda
python benchmarks/accuracy_response.py --device cpu
python benchmarks/accuracy_response.py --device cuda
python benchmarks/network_grad.py --device cpu --task chain --sites 128
python benchmarks/network_grad.py --device cpu --task chain --sites 384
python benchmarks/network_grad.py --device cuda --task chain --sites 24
python benchmarks/network_grad.py --device cuda --task cell --D 3 --chi 24 --sweeps 5
python benchmarks/network_grad.py --device cuda --task cell --D 3 --chi 24 --sweeps 5 --checkpoint
python benchmarks/torch_grad.py --device cuda --double --sizes 8 10 12 --max-reference 12
python benchmarks/large_mps.py --device cuda
python benchmarks/torch_grad.py --device cpu --double --chain-sites 128 --chain-bonds 128 --repeats 3
python benchmarks/torch_grad.py --device cpu --double --chain-sites 256 --chain-bonds 256 --repeats 3
```

Set START to the same future Unix timestamp on both hosts, after allowing
time for setup. Run the first two commands on separate hosts, then
[merge the two records](device_scan.py) locally. Omit rank and start for
the full single-device baseline.

```sh
python benchmarks/device_scan.py --device mps --rank 0 --count 8192 --start "$START" > metal.json
python benchmarks/device_scan.py --device cuda --rank 1 --count 8192 --start "$START" > cuda.json
python benchmarks/device_scan.py --merge metal.json cuda.json
```

The [distributed transform](../docs/MULTI_GPU.md) has its own runner.
On a physical two-GPU CUDA or ROCm host, use the corresponding command
below. The checks reject mismatched runtimes, unavailable devices and
nonfinite gradients. Only NVIDIA hardware supports the dense XOR kernels.

```sh
python benchmarks/verify_accelerator.py cuda13 --devices 2 --network-grad
python benchmarks/verify_accelerator.py rocm --devices 2 --network-grad
```
