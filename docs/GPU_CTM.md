# Local magic on an infinite square lattice

A periodic `UnitCellIPEPS` describes an infinite state using one repeating
rectangle. Corner transfer matrix renormalization (CTMRG) approximates the
environment of this rectangle. One call to `magicq.gpu_ctm.ctmrg` returns
the density matrix of **every site**. Complex phases, unequal virtual
dimensions and different physical dimensions within the cell are supported.

## A checkerboard state

Install the checkout with the CuPy extra matching the runtime, for example
`python -m pip install '.[cuda12]'`. The following state has Ising weights
and alternating local phases. Its four site tensors are listed row by row.
Each tensor uses the axis order up, left, down, right, physical.

```python
import numpy as np
import magicq as mq
from magicq import gpu_ctm

k, field = 0.12, 0.18
spin = np.array([1.0, -1.0])
f = np.stack([np.full(2, np.sqrt(np.cosh(k/2))), spin*np.sqrt(np.sinh(k/2))], axis=1)

def site(phase):
    v = np.exp((field + 1j*phase)*spin/2)
    return np.einsum("su,sl,sd,sr,s->uldrs", f, f, f, f, v)

a, b = site(0.3), site(-0.3)
cell = mq.UnitCellIPEPS(2, 2, [a, b, b, a])
for chi in (4, 8):
    result = gpu_ctm.ctmrg(cell, chi=chi, iterations=32, tolerance=1e-8)
    print(chi, result.converged, result.residual, result.min_relative_gap)
    rho = result.density(0, 0)
    print(float((rho[0, 0] - rho[1, 1]).real), float(2*rho[1, 0].imag))
```

At both ranks the first site's Pauli means are approximately
$\langle Z\rangle=0.298995$ and $\langle Y\rangle=-0.274391$.
The sign of the second mean reverses on the other sublattice.
To measure the local mixed-state witness on CUDA, use the same device array.

```python
from magicq import gpu

if result.converged:
    print(float(gpu.moments(rho).witness2))
```

This example gives about 0.186470 on either sublattice.
A positive witness certifies local magic for a physical qubit density.
A nonpositive value is inconclusive. Check stability against larger boundary
ranks before interpreting a near-zero result.

## Device selection

- The default `backend="cuda"` uses the current CuPy device and stream.
  The cell starts on the host. CTMRG keeps the network and output densities
  on the GPU. Rank decisions and diagnostics synchronize with the host.
  Use `rho.get()` for an explicit host copy.
- `backend="rocm"` requires an experimental HIP build of CuPy with working
  double-precision SVD and Hermitian eigensolvers. This route needs separate
  validation on AMD hardware. The CUDA witness example uses NVIDIA kernels.
- For CPU verification, add `backend="numpy"` to the solver call and use
  `mq.moments(rho).witness2`. The independent C++ implementation is
  `cell.ctmrg_density(0, 0, chi=8)`. GPU initialization failures propagate.
- `batch_ctmrg` divides independent cells between GPUs. Each device holds a
  complete environment for one cell at a time. Outputs are NumPy arrays in
  input order. Pass distinct visible device IDs, or omit `devices` to use
  up to one device per cell. A single environment must fit on one device.

```python
cells = [mq.UnitCellIPEPS(1, 1, [site(angle)]) for angle in (0.0, 0.1, 0.2)]
results = gpu_ctm.batch_ctmrg(cells, chi=8)
for sample in results:
    print(sample.converged, sample.density(0, 0))
```

## Numerical checks

Each sweep moves left, right, up and down. The largest Euclidean change
among normalized corner spectra defines `residual`. It must stay within
`tolerance` for at least `max(2, rows, cols)` consecutive sweeps.
`converged` also checks the following conditions.

- The largest Frobenius norm of $\rho-\rho^\dagger$ before symmetrization
  is below $10^{-7}$. The minimum eigenvalue of the Hermitian densities
  is at least $-5\times 10^{-9}$. No eigenvalues are clipped.
- `min_relative_gap` is the minimum of $1-s_{\chi+1}/s_\chi$ over
  projections reaching the rank cap with a further singular value, or
  one when there are no such cuts. A gap at most $10^{-10}$ flags a
  symmetry multiplet that may have been split. Increase `chi` and rerun.

The method follows [directional CTMRG](https://doi.org/10.1103/PhysRevB.80.094403)
with two-site oblique projectors as in the
[MagicQ C++ solver](../src/tensor_networks/ctm.cpp). See also the
[supplementary projector construction](https://doi.org/10.1103/PhysRevLett.113.046402).
A Hermitian basis on doubled legs permits real double-precision contractions.
Fusing the adjacent corner or projector into the edge before absorbing the
site replaces an enlarged edge of size $O(\chi^2 D^6)$ by intermediates of
size $O(\chi^2 D^4)$ for uniform virtual dimension $D$. The double layer
still takes $O(D^8)$ entries per site. The default 1 GiB `workspace_bytes`
guard estimates live arrays per worker. Reserve additional space for memory
pools and vendor SVD routines. Dense SVD can dominate at large $\chi$.

For $D=4$ one real double layer alone occupies 512 KiB per site.
At $D=8$ it occupies 128 MiB per site, before counting corners, edges
and factorization buffers. Doubling $D$ multiplies this storage by 256.
Measure a single cell before launching a batch. The timing results cover
$D=2$ and $D=3$. No large-$D$ speedup is assumed.

## Reproducible timing

Run from the checkout. The second command requires the
[pinned YASTN checkout](https://github.com/yastn/yastn/tree/0d44f18ea8f5f04cd6fd88fda25e2fd70ddf4c11)
on `PYTHONPATH` and its dependencies. The GPU comparison uses PyTorch on
the selected GPU. Add `--backend numpy` for a CPU comparison.

```sh
python benchmarks/gpu_ctm.py --bond 3 --chi 48 --sweeps 3 --repeats 3
python benchmarks/gpu_ctm.py --bond 3 --chi 24 --sweeps 24 --repeats 3 --peer --check-tail
```

Both commands compute all twelve Pauli means of a complex $2\times2$
cell. They check results and corner residuals against the C++ CPU solver.
Each method warms up once. Measured calls include data transfers, a fresh
environment, the requested sweeps and returning the observables to the
host. Method order rotates. The fixed sweep protocol sets tolerance to
zero, so `converged` may remain false even for very small residuals.
`--check-tail` measures the largest change in any Pauli mean after one
additional untimed sweep. YASTN uses its default enlarged-corner
projectors and sweep order. Compare observable differences alongside
timings, since the methods can reach different finite-rank estimates.

For a check independent of CTMRG, run
`python benchmarks/gpu_plaquette.py --backend cuda` with the same YASTN
checkout. The test contracts a four-spin wavefunction directly, then
varies the environment rank until the two solvers recover its observables.
See the [rank scan](../benchmarks/ACCELERATORS.md#exact-plaquette-check).
