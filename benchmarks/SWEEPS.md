# GPU DMRG in MagicQ 0.7.0

Three experiments answer different questions. The [rank test](../docs/BOND_DMRG.md)
certifies a highly entangled wave function. A [local benchmark](../docs/PAIR_ACTION.md)
isolates one repeated tensor contraction. The spin chains below compare
time to a shared accuracy target starting from product states.

## Full sweeps at rank 2048

On an A100-SXM4-40GB the central Schmidt rank grew from 1,024 to 2,048
in one complete forward and backward sweep of 22 spins. Both directions
split a 2,048 by 2,048 matrix at the center. All 42 bond updates ran.
The Hamiltonian couples 11 nested spin pairs through XX and ZZ terms.
The exact ground state is a product of Bell pairs with energy −22.
Reconstructing the final state on the CPU verifies the energy residual,
the overlap and a positive lower bound on the smallest Schmidt coefficient.
Only one cut has rank 2,048. Sustaining that rank along a long interacting
chain remains an open scaling test.

| Implementation | Arithmetic | Median (s) | Live peak (MiB) | Actions (ms) | SVDs (ms) | Max residual |
|---|---|---:|---:|---:|---:|---:|
| 0.6.0 | Real | 2.967 | 7173.9 | 742 | 1755 | 1.08e−11 |
| Initial factorization | Real | 2.553 | 2454.0 | 432 | 1819 | 8.00e−12 |
| Final | Real | **2.516** | **2453.9** | **423** | 1800 | 8.00e−12 |
| Initial factorization | Complex | 4.931 | 4609.2 | 1466 | 2614 | 2.33e−11 |
| Final | Complex | **4.902** | **4545.2** | **1447** | 2588 | 2.33e−11 |

The real case cut wall time by 15.2% and live pool use by 65.8% relative to
commit `bcb65c8`. SVDs now dominate this solve. The small changes between
the two factorized variants are descriptive. The seeds differ between
real and complex cases. Within each case the input, cutoff, solver
tolerance, iteration limits and hardware are fixed.

Each time is the median of three calls after one warmup. The residual
column covers all four calls. A separate verified run records CUDA event
sums and peak live CuPy pool allocations, including resident input and
excluding allocations outside that pool. The event sums omit other work.
Timing covers environment construction, transfers into the solver, local
optimization, splits and energy evaluation. CPU reconstruction is separate.

The lowest certified Schmidt coefficient exceeds 0.02209708 in both
final runs. Their absolute energy errors are below 8e−15. On the T4,
the initial factorization reached rank 2,048 with a median real time
of 46.35 s and a live pool peak of 2,454 MiB. A separate final-build
solve on this card passed with residual 8.42e−12. That single solve is
a functional check. At rank 1,024 the real median moved from 10.03 s
to 5.84 s on the T4 and from 0.889 s to 0.800 s on the A100 between
0.6.0 and the initial factorization.

## Two-site action

For a five-channel Pauli sum, MagicQ applies the two virtual matrices
separately and fuses the four spin components into the output. The general
projected method remains available for other operators. The quimb
`array_contract` comparison has access to the same small spin matrices.
Each input is a dense synthetic environment. At virtual dimension 2,048,
the two-site center is 4,096 by 4,096, twice the linear dimension of
the largest split in the rank test.

| GPU | Bond | Arithmetic | Factored (ms) | Projected (ms) | quimb (ms) |
|---|---:|---|---:|---:|---:|
| A100 | 512 | Real | 1.024 | 1.463 | 1.037 |
| A100 | 512 | Complex | 2.866 | 5.138 | 2.902 |
| A100 | 1024 | Real | 5.572 | 10.16 | 6.185 |
| A100 | 1024 | Complex | 19.44 | 36.92 | 20.82 |
| A100 | 2048 | Real | 38.75 | 74.47 | 42.68 |
| A100 | 2048 | Complex | 150.87 | 293.29 | 159.19 |
| T4 | 512 | Real | 53.33 | 87.11 | 47.48 |
| T4 | 512 | Complex | 186.0 | 371.8 | 180.6 |
| T4 | 1024 | Real | 354.2 | 705.1 | 369.8 |
| T4 | 1024 | Complex | 1443 | 2895 | 1465 |

On the A100 at 2,048 the incremental live peak fell from 1,920 to
384 MiB for real inputs and from 3,840 to 768 MiB for complex inputs.
Those values exclude the resident inputs. At 512 on the T4, quimb had
the shortest median in both precisions. T4 measurements use three
groups of two applications at 512 and three single applications at 1,024.
The timed interval includes one setup per group of applications and
a stream synchronization. We divide by group size, rotate method order
and discard one warmup. A100 measurements below 2,048 use five groups
of three applications. At 2,048 we use three groups of two. The
agreement criterion is relative vector error below 1e−11 in the same
arithmetic. Small timing differences can vary across machines.

## Long chains

The [open XX chain](../docs/ACCURACY_CHAIN.md) has a free-fermion solution.
For the [interacting XXZ chain](../docs/CHAIN_INTERACTING.md) at anisotropy
0.75, TeNPy independently solves the problem with conserved magnetization.
Two opposite initial patterns and caps of 96 and 160 agree to 2.13e−10 in
energy per site and 5.59e−8 in maximum two-site trace distance. We use
the second numerical reference. TeNPy is outside the timed comparison.

Both timed solvers run on the same A100 in real FP64 with the same
Néel input, cap 64 and six complete bidirectional sweeps. Every trial
must meet both targets, absolute energy error per site below 1e−7 and
trace distance below 1e−4 on **every** neighboring pair. The time includes
input upload, local solves, synchronization and return of a host MPS.

| Chain | MagicQ median (s) | quimb DMRG2 + CuPy median (s) | Ratio |
|---|---:|---:|---:|
| XX, 128 sites | 21.47 | 79.31 | 3.69 |
| XXZ, 96 sites | 12.13 | 42.33 | 3.49 |

Ratio means peer time divided by MagicQ time. After one warmup, measured
times ranged from 21.43 to 21.61 s versus 79.24 to 79.97 s for XX and
from 12.12 to 12.15 s versus 41.62 to 42.44 s for XXZ. Across both
methods and all four calls, the largest errors were 1.36e−8 per site
and 2.02e−6 in trace distance on XX, and 4.64e−9 and 1.22e−6 on XXZ.

The [adapter](chain_gpu_peer.py)
keeps quimb 1.16.0's sweeps, contraction paths, matrix products and SVDs.
It supplies CuPy dense or iterative diagonalization with the current
two-site state as the initial vector for iterative solves. Each solver
executes 1,524 local updates on XX and 1,140 on XXZ. Their convergence
rules and numbers of Krylov products can differ. Both solve small Ritz
problems on the host. These results apply to this adapter and these
accuracy criteria. Long-range correlators were outside the test.

The long chains used the first optimization pass. Both caps are below
the size at which the final large-bond contraction changes take effect.
The distribution includes the changed first-pass modules alongside
the prior solver for comparison.

## Hardware checks

[Two independent CUDA workers](../docs/PHYSICAL_DEVICES.md) ran on a
40 GB A100 and a Tesla T4 in separate Colab runtimes with CuPy 14.0.1
and CUDA 13. Each host exposed one GPU. Both checked an eight-site
complex XXZ solve against exact diagonalization before splitting an
18-qubit Pauli transform by XOR index.

| Worker | Anisotropy | DMRG residual | Repetitions of own half | Summed CUDA event time (s) |
|---|---:|---:|---:|---:|
| A100 | 0.50 | 7.62e−15 | 17 | 14.68 |
| T4 | 1.25 | 2.04e−14 | 2 | 23.73 |

The [merged result](data/dual_07/combined.json) has 14.68 s of overlap
by host clocks. The reducer used the last result from each worker.
All fields agree with a full A100 calculation to within 3.18e−21
in absolute terms. The workers repeated different amounts of work
during the window. This checks the distributed result, and gives
no scaling estimate. Each DMRG state stays on one device.

Single-host dual GPU and AMD ROCm execution remain unverified. The
accessible CPU partition listed no GPU resources, and an allocated
EPYC node lacked both a KFD device and the ROCm utility. The Metal
checks exercise supported observables on an Apple M4. They do not
exercise ROCm or replace a CUDA sweep.

## Rechecking the results

Run these commands at the repository root with MagicQ and NumPy installed.
The [A100](data/a100_07), [T4](data/t4_07), [two-host](data/dual_07)
and [Apple](data/m4_07) records travel with the source archive. The
Python installation packages omit the data.

```bash
a=benchmarks/data/a100_07
b=benchmarks/data/t4_07
d=benchmarks/data/dual_07
python benchmarks/bond_report.py "$a"/{prev[0-9]*,real*,complex*,final*,pair*}.jsonl "$b"/t4{prev,real,pair}*.jsonl
python benchmarks/bond_report.py --functional "$b"/t4final2048.jsonl benchmarks/data/m4_07/*.jsonl
python benchmarks/accuracy_chain_report.py "$a"/{xx128,prevxx96}.jsonl
python benchmarks/chain_interacting.py check "$a"/xxz96.json "$a"/xxz96.jsonl
python benchmarks/physical_devices.py merge "$d"/rank{0,1}.json
```

The `prev` records use the 0.6.0 solver, including an additional 96-site
XX baseline with a smaller cap and five sweeps. On the A100 the files
`real2048` and `complex2048` contain the first pass and the names starting
with `final` contain the fused implementation. All `pair` action records
use the fused path. The [CUDA test log](data/a100_07/cuda.log)
and [notebook output](data/a100_07/notebook.log) cover the final Linux
wheel. Optional checks skip when the required hardware or package is
absent.
