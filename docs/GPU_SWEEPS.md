# GPU ground states and quenches

Use two-site DMRG to prepare a low-energy state, then two-site TDVP to
follow it after a Hamiltonian change. Both routines accept a Hermitian
`magicq.OperatorMPO` and a normalized open-chain `MPS` or `GpuMPS`.
Inputs stay unchanged. The CUDA backend uses CuPy, double precision
and the current NVIDIA device and stream. Keep both fixed while using a
GPU state.

## First run

Install the checkout with the extra matching your CUDA libraries, for
example `python -m pip install '.[cuda12]'`. This eight-spin calculation
has a ground-state energy near −3.3749325987.

```python
import magicq as mq
from magicq import gpu_sweeps as sweeps

initial = mq.MPS.product("01" * 4)
h = mq.OperatorMPO.xxz(8)
ground = sweeps.dmrg(h, initial, sweeps=5, max_bond=16)
print(ground.sweep_energies, ground.sweep_converged)

quench = mq.OperatorMPO.xxz(8, delta=0.5)
run = sweeps.tdvp(quench, ground.state, dt=0.05, steps=4, max_bond=16)
print(run.times, run.energies)
```

The spin convention is $S^a=\sigma^a/2$. The leftmost character of the
input specifies site zero. The energy at time zero uses the new Hamiltonian,
so it can differ from the ground-state energy.

For experimental AMD support use a HIP build of CuPy and pass
`backend="rocm"` to both sweep calls. This selects the same tensor
contractions and the portable reorthogonalization path. A runtime mismatch
raises an error before the sweep. Hardware validation of the AMD path
remains pending. Use `run.state.to_cpu()` for CPU observables on AMD.

## Measure a subsystem

CUDA returns a `GpuMPS`. Reuse it for another sweep, a TEBD step or a
local mixed-state calculation. Only the chosen block needs a dense matrix.

```python
from magicq import gpu

rho = run.state.reduced([3, 4])
print(float(gpu.moments(rho).witness2))
print(run.discarded_weight_sum, run.largest_bond)
host_mps = run.state.to_cpu()
print(quench.expectation(host_mps))
```

A positive witness certifies magic. A nonpositive witness is inconclusive.
The host conversion transfers only site tensors. For an explicit CPU check
of the same algorithm, pass `backend="numpy"` to **both** sweep functions
in the first example. NumPy returns a native `MPS`. For the C++ CPU
implementation use `mq.dmrg` and `mq.tdvp`.

## Numerical controls

- `max_bond` caps each Schmidt rank. Zero removes the hard cap.
  `cutoff` limits the relative sum of squared singular values discarded
  at a split, unless the cap requires dropping more. Each retained
  spectrum is normalized. Compare results at increasing caps.
- DMRG visits each bond in both directions per sweep. The local solver
  minimizes energy before truncation. The final sweep reports the largest
  local Ritz residual and the sum of discarded weights.
  `sweep_converged` requires the absolute energy change and this residual
  to be at most `tolerance * (1 + abs(energy))`. Use `early_stop=False`
  for fixed sweep counts. Check different starting states and seeds to
  detect trapping in an excited subspace. Small `initial_jitter` perturbs
  the local Krylov seed. Set it to zero for an unperturbed start.
- With `initial_jitter=0`, DMRG can keep the MPS, environments and Krylov
  vectors in `float64` when every input site is exactly real and the MPO
  admits a real representation through local channel phases. For example,
  an XXZ term with two imaginary $Y$ operators can move a factor of $i$
  across the common bond. The test has no numerical tolerance. An
  unresolved phase, a complex starting state or nonzero jitter keeps the
  calculation in `complex128`. Set `real_if_possible=False` to force this
  path. Returned states and real-time TDVP always use `complex128`.
  Different arithmetic can select different vectors in degenerate
  eigenspaces. Compare energies and observables before comparing states.
- TDVP evolves adjacent pairs forward by half a step. At each interior
  site it evolves the updated center backward by the same interval to
  remove the overlapping tangent projection. Reversing the direction
  completes the symmetric step. Repeat with half the time step. Energy
  drift and discarded weights are diagnostics, with no global error bound.
- The local solver diagonalizes projected spaces of dimension at most 32
  directly. Larger spaces use twice-reorthogonalized Lanczos with a
  configurable `krylov_dimension`. On CUDA, real and complex vectors with 33 to 16,384
  elements use fused FP64 reductions and updates. Other vectors use
  library matrix-vector products. Pass `cuda_fusion=False` to use
  library operations at every size. DMRG can restart up to
  `local_restarts` total attempts. TDVP halves a local interval when
  the estimated exponential defect exceeds `tolerance`.
- CPU control reads small tridiagonal projections in batches of eight
  iterations, singular values at each truncation and scalar diagnostics.
  For local vectors with at least 65,536 entries it also checks after
  steps 1, 2 and 4. A nearly invariant subspace can finish early. The
  final DMRG residual is still measured by applying the operator.
  MPO environments and the Krylov basis remain on the selected backend.
  Each bond reuses the adjacent environment. For a two-site center $X$,
  the matrix action is $\sum_g L_g X R_g^T$. At projected dimensions
  up to 128 per side on GPU or 256 on CPU, two packed matrix products amortize the layout
  change across Krylov iterations. Larger systems use batched products,
  switching to a channel loop when a single batch of intermediates
  exceeds 64 MiB. On CUDA the second product accumulates directly
  into the output using cuBLAS. Only the output and one scratch matrix
  remain live. The portable path needs up to three matrices. The projected factors and Krylov basis are additional.
  For chain length $N$, MPO bond $w$,
  MPS bond $D$ and Krylov dimension $m$, environments require
  $O(NwD^2)$ storage and the basis $O(mD^2)$. Allow additional solver
  workspace. Small bonds can favor the CPU because GPU launches and
  synchronizations have a fixed cost.
- The routines use dense bond spaces, one device and a time-independent
  Hermitian MPO per call. Local consistency checks cannot certify a custom
  MPO's global Hermiticity. They provide no symmetry-sector guarantee.

## Spin operators at large bonds

The two-site solver examines MPO coefficients when the smaller outer
bond reaches 128 and the larger one reaches 256. An MPO channel may
select a single left environment and a single right environment. Its
two spin matrices can then act on a four-component index separately
from the two large matrix products. Operators sharing an environment
pair add into a single four-by-four matrix. The test uses exact structural
zeros. It does not discard small coefficients.

For a virtual dimension $D$ on both sides, a projected channel multiplies
two pairs of $2D$-square matrices. Separating the physical legs gives two
products of a $D$-square matrix with four $D$-square blocks. The leading
multiplication count falls by half. This estimate omits the physical
operator and memory traffic. It does not predict the time for the
singular value decomposition. The implementation can mix factored and
projected channels. If most channels need full projections, it retains
the original dense action.

When a transfer has one incoming environment per outgoing channel and
its spin operator is proportional to a Pauli matrix, the solver can move
the spin permutation onto the site tensor. Consecutive channels with
the same local factor share a packed site. The solver builds the new
environment without storing all projected matrices. A CPU SVD failure
on a finite matrix triggers one retry with its axes transposed. A second
failure propagates to the caller.

See the [contraction benchmark](PAIR_ACTION.md), [rank certificate](BOND_DMRG.md)
and [device checks](PHYSICAL_DEVICES.md). For an end-to-end comparison,
follow the [same-device protocol](ACCURACY_CHAIN.md#same-device-dmrg).

## Reproduce the checks

Run the commands from an installed checkout. The first benchmark checks
an open Heisenberg chain followed by a quench to XXZ anisotropy 0.5. Both
evolutions start from the same native C++ ground state. The second compares
against quimb's CPU DMRG2 and requires quimb in the environment.

```sh
python -m pytest -q tests/python/test_gpu_sweeps.py
python benchmarks/gpu_sweeps.py --sites 24 --bond 32 --sweeps 5 --steps 3 --repeat 3
python benchmarks/gpu_peer.py --sites 24 --bond 32 --sweeps 4 --repeat 3 --threads 2
python benchmarks/dmrg_kernel.py --bond 1024 --channels 5 --repeat 5 --iters 3
```

Use `--backend numpy` for a CPU-only check or `--backend rocm` with HIP CuPy. Timings
include solver setup and GPU state transfers to and from the host.
Repetition zero warms up each solver and is excluded from medians.
Repeat either CUDA run with `--no-fusion` to isolate the effect of the
reorthogonalization kernels.
The quimb comparison pairs a right and a left pass into one sweep,
matches cap, cutoff and local tolerance, and disables initial jitter.
Both solvers use `complex128` by default. For a matched real comparison
use `--dtype float64`, which omits the complex-only native C++ solver.
Native C++ may stop early. The log includes actual sweep counts.
The peer check rejects a final energy spread or individual last-sweep
shift above $10^{-7}$. This compares reported accuracy on one model,
without equating CPU timings to GPU-only throughput.

The final command isolates the two-site Hamiltonian action on synthetic
dense inputs, including one packing step per group of iterations. It
checks both double-precision types against the previous contraction,
rotates timing order and synchronizes the device. The separate memory
pass records peak live allocations through CuPy's array pool or NumPy's
traced allocations. Inputs, the Krylov basis and allocations outside that
allocator are excluded. This measures workspace for one action. To check
that a full solve actually reaches bond 1024, use
`python benchmarks/bond_dmrg.py --pairs 10` and inspect the returned
Schmidt-rank certificate and residual.

Algorithm references include [two-site DMRG](https://doi.org/10.1016/j.aop.2010.09.012)
and [projector-splitting TDVP](https://doi.org/10.1103/PhysRevB.94.165116).
