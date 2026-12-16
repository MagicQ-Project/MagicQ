# Research workflows for open spin chains

## Restart an XXZ run

A checkpoint stores a finite MPS at a completed step. Start from a Néel state
on 64 sites and save after each pair of time steps.

```python
import magicq as mq
from magicq.workflows import run_xxz

run_xxz("chain.mq", initial=mq.MPS.product("01" * 32),
        dt=0.04, until=4, every=2, truncation=mq.Truncation(32, 1e-12))
```

Resume in another Python process using the same MagicQ version.

```python
import magicq as mq
from magicq.workflows import run_xxz

run = run_xxz("chain.mq", until=8, every=2)
rho = run.state.reduced([30, 31, 32, 33])
print(run.step, run.metadata["largest_bond"], mq.moments(rho).witness2)
```

The target is step 8 in total. A second call with the same target returns
the stored result. Specifying an earlier target, changing model parameters
or supplying an initial state at an existing path raises an exception.
The first checkpoint is written at the first completed interval or final
step, whichever comes first. Only one process should write each path.

The solver is second-order open-chain XXZ TEBD. The field
`run.metadata["energies"]` contains the initial energy and one entry per
step. The cumulative `discarded_weight_sum` and peak `largest_bond` help
diagnose truncation. Assess convergence with smaller time steps, tighter
cutoffs and larger bonds. Reconstruction may change the internal gauge and
roundoff. Compare physical observables across restarts.

## Preserve a sampling stream

Use the lower-level functions to record a finite MPS from any calculation
and optional JSON metadata. The generator must use NumPy PCG64 or PCG64DXSM.
Each call to the native sampler consumes a separate seed. Save at the boundary
between sampling batches to recover the next seed.

```python
from numpy.random import default_rng
from magicq.workflows import load_mps, save_mps

rng = default_rng(21)
seed = int(rng.integers(2**63))
estimate = run.state.sample_sre2(100, seed)
save_mps("sample.mq", run.state, step=run.step,
         metadata={"samples": estimate.samples, "last_seed": seed}, rng=rng)
saved = load_mps("sample.mq")
next_seed = int(saved.rng.integers(2**63))
```

Use the same library versions for reproducible streams. This saves a
NumPy generator between calls. The format does not capture a partially
executed native call or a solver's private environments.

The archive uses a JSON header (16 MiB limit) and separate little-endian
complex128 site tensors. Loading checks format, dimensions, ZIP checksums,
finite entries and state normalization. A temporary file is flushed before
atomic replacement. Use storage that supports atomic same-directory renames.
Only load files from trusted sources.

## Measure an existing TeNPy state

This optional example uses `physics-tenpy==1.1.1`. The input can be a
normalized finite spin-1/2 MPS produced by a separate simulation.

```python
from tenpy.networks.mps import MPS
from tenpy.networks.site import SpinHalfSite
from magicq.workflows import from_tenpy

site = SpinHalfSite(conserve="Sz")
psi = MPS.from_product_state([site] * 40, ["down"] + ["up"] * 39,
                             bc="finite", unit_cell_width=40)
state = from_tenpy(psi, max_bytes=128 * 1024**2)
assert state.reduced([0]).probability(1) > 0.999999
```

The adapter reads TeNPy's canonical B tensors in `vL, p, vR` order. Each
internal Schmidt spectrum appears once. Call `canonical_form()` on a copy
first if the input has undefined canonical form. Each site's label mapping
is used even when charge sorting changes its level order. The default maps
up to 0 and down to 1. Set `basis=("down", "up")` for the opposite choice.
Site zero remains the first site and is MagicQ's least significant bit.

Local charge blocks are expanded to dense site tensors. The full state
vector is never formed. Both `from_tenpy` and `load_mps` accept
`max_bytes` to check the total size of one set of complex128 tensors
before allocation. Budget additional memory for input tensors, copies and
canonicalization workspaces. Charge labels are lost in the imported MPS.

## Reproduce the CPU checks

The [comparison script](../benchmarks/tenpy_interop.py) evolves the same
Néel state using the isotropic open XXZ Hamiltonian with unit exchange.
It compares independent TEBD results on a central four-site block and
checks the imported TeNPy state against TeNPy's own reduced state.
These are distinct errors. Gate ordering, merged half steps and local
truncation can change the independent evolution.

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python benchmarks/tenpy_interop.py --sites 40 128 256 --repeat 5
python benchmarks/tenpy_interop.py --sites 128 --steps 24 --dt 0.1 --bond 64 --repeat 10
```

[Local measurements](../benchmarks/data/apple/tenpy-interop.csv) used
an Apple M4, Python 3.14.2, NumPy 2.5.5, TeNPy 1.1.1 and the MagicQ 0.2.0
CPU wheel with this adapter. Both packages started with constructed models
and initial states. Each timed call includes gate setup. MagicQ builds its
energy operator and evaluates each step's energy. TeNPy constructs its engine
and merges adjacent half steps. Neither timer includes transfer between
packages. The first repetition warms up each code. The execution order
alternates between repetitions. The host was shared with other local work.

At 128 sites, 24 steps of 0.1, bond cap 64 and cutoff 1e-12, the
median paired TeNPy/MagicQ time ratio was 1.55 for dense TeNPy and
1.64 with TeNPy charge conservation. MagicQ used its dense MPS solver
in both series. Here are the per-series medians over ten measured pairs.

| TeNPy mode | MagicQ (s) | TeNPy (s) | Import (ms) | Paired ratio, 95% interval |
|---|---:|---:|---:|---:|
| Dense | 2.395 | 3.447 | 23.4 | 1.55 [1.36, 1.76] |
| Conserved Sz | 1.583 | 2.636 | 20.5 | 1.64 [1.62, 1.76] |

The intervals are percentile bootstraps of the median of paired ratios
(10,000 resamples of ten pairs, NumPy default generator seeded with
1234 separately per series). Changing machine load is evident in the
different times for the same MagicQ solver across series. The results
describe these two local experiments only. The largest absolute central
block element difference was 9.42e-8 for independent evolutions and
1.55e-12 after importing TeNPy's own MPS. The corresponding independent
evolutions differed by at most 4.79e-7 in the block witness.

### Development build

A [fresh run with the 0.3.0 preview](../benchmarks/data/apple/tenpy-preview.csv)
used the second command above with the same M4 and software versions.
Each series again contains ten measured pairs. The medians across series
for MagicQ agree within 0.004 s in this run.

| TeNPy mode | MagicQ (s) | TeNPy (s) | Import (ms) | Paired ratio, 95% interval |
|---|---:|---:|---:|---:|
| Dense | 1.438 | 2.119 | 15.4 | 1.47 [1.43, 1.48] |
| Conserved Sz | 1.435 | 2.320 | 18.0 | 1.61 [1.60, 1.62] |

The maximum four-site matrix element differences were 9.42e-8 after
independent time evolution and 1.55e-12 after import. The witness differed
by up to 4.79e-7 after independent evolution. The timing differences
between the two runs cannot establish a change in TEBD speed across
MagicQ versions. Both versions use the same CPU TEBD kernel.
