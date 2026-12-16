# Infinite tensor networks on CPUs

These qubit measurements predate the addition of mixed local dimensions. They do not measure arbitrary gates. [Raw measurements](infinite.csv) include warm-up rows (rep 0) and single-run stress cases. Empty fields denote quantities the driver did not record.

## Peer comparison

The comparator is [YASTN](https://github.com/yastn/yastn/tree/0d44f18ea8f5f04cd6fd88fda25e2fd70ddf4c11) with its dense NumPy backend, [EnvCTM and evolution_step_](https://yastn.github.io/yastn/fpeps/evolution.html). Both codes read identical complex128 site values with axes up, left, down, right and spin. The C++ driver generates the initial cell with seed 75 and saves the peak-normalized tensors for the peer. Pauli Z is measured at (0,0). The second timed task independently builds a fresh environment and fits one horizontal isotropic Heisenberg gate with dt=0.1, fixed D and at most eight ALS steps. Both start with an SVD. YASTN also refreshes a local bond environment after truncation. MagicQ returns a cell without a cached updated environment. Timings describe those user-facing operations. They cannot isolate ALS speed.

Rows list cell rows, columns, D, chi and sweep count. Ratios are YASTN time divided by MagicQ time. Medians exclude repetition zero and use three warm repeats. The comparison fixes sweep counts, with tolerance zero on the MagicQ side, so the stable flag is not a requirement for those rows. Different projectors, metric regularization and ALS stopping rules imply different finite-chi answers. Compare the absolute gaps alongside timing. Neither code serves as an exact reference for these random infinite systems.

East China A, AMD EPYC 7H12, GCC 13.2.0 Release. Eight cases ran concurrently with single-thread settings in a shared allocation. Each pair ran MagicQ first. There was appreciable timing scatter. At chi 8 the warm MagicQ solve-plus-gate measurements were 0.849, 0.129 and 0.128 s. The largest speed ratio is especially uncertain. These measurements are specific to the chosen implementations, workloads and scheduling.

For the same 2×2, D=2 cell, MagicQ Z moved from −0.07690190 at chi 8 to −0.07689251 at chi 16 and −0.07688570 at chi 64. The latter used adaptive stopping. The change with chi greatly exceeds the corner stopping tolerance. Check physical observables at several chi values.

| cell, D, chi, sweeps | MQ Z (s) | YASTN Z (s) | ratio | MQ FU (s) | YASTN FU (s) | ratio | abs Z gap | abs fit gap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2-2-2-16-24 | 0.5703 | 2.173 | 3.81 | 0.5703 | 2.207 | 3.87 | 7.39e-06 | 5.85e-08 |
| 2-2-2-8-24 | 0.3319 | 1.32 | 3.98 | 0.1285 | 1.342 | 10.44 | 1.8e-05 | 1.68e-06 |
| 2-2-3-12-18 | 1.379 | 3.033 | 2.20 | 1.386 | 3.098 | 2.24 | 1.38e-05 | 1.88e-06 |
| 3-2-2-12-24 | 0.4458 | 3.166 | 7.10 | 0.4463 | 3.106 | 6.96 | 2.85e-05 | 5.72e-07 |

## Stress tests

| cell, D, chi, limit | sweeps | residual | stable | seed | final | metric correction | solve + gate (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2-2-2-64-48 | 20 | 2.9685e-08 | 1 | 0.038814 | 0.037633 | 4.2058e-15 | 12.053 |
| 2-2-4-24-40 | 12 | 9.6754e-09 | 1 | 0.041682 | 0.041555 | 6.2918e-15 | 23.057 |
| 3-2-3-32-40 | 16 | 1.3792e-09 | 1 | 0.040244 | 0.039681 | 5.3001e-15 | 19.713 |
| 4-4-2-32-48 | 19 | 1.6534e-09 | 1 | 0.0379 | 0.036725 | 2.7991e-15 | 7.9574 |

Each pressure case is a single run with tolerance 1e-7. The stable column refers to the observable criterion. Gate convergence is recorded separately in the raw CSV. The stress tests sweep different limits independently. No single run combines all maximum parameters.

## Reproduction

Build the benchmark target magicq_ctm in Release mode. For the comparator, use Python 3.10 with NumPy 1.26.4, SciPy 1.13.1, h5py 3.11.0, opt_einsum 3.4.0 and tqdm 4.70.2. Place the pinned YASTN checkout on PYTHONPATH. The numeric arguments are rows, columns, D, chi, sweeps, timed repetitions and the shared binary filename. Run the following from the MagicQ directory.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
build/magicq_ctm 2 2 2 16 24 3 cell.bin
python benchmarks/ctm_peer.py 2 2 2 16 24 3 cell.bin
build/magicq_ctm 2 2 4 24 40 0 stress.bin
```
