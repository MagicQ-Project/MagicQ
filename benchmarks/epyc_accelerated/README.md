# Exact moments on AMD EPYC

These tests time the C++17 dense complex128 kernels, including thread launch.
The inputs use one identical spinor at each site with amplitudes
`cos(0.731)` and `exp(i 0.547) sin(0.731)`. For the mixed case, an independent
depolarizing channel of strength 0.12 acts on each site. The benchmark
explicitly builds a dense state vector or full density matrix. Construction,
Python dispatch and matrix validation are outside the timed region. The
generator provides physical inputs by construction and passes non-owning
views to the same native kernels used by the public interface.

For each input, the benchmark records one full Pauli transform and, separately,
evaluation at 101 probabilities of additional uniform terminal depolarization
using the resulting weight spectra. For the Bloch components x,y,z after both
channels the analytic second and fourth moments have the form
`[(1+x^k+y^k+z^k)/2]^n`, for k equal to 2 or 4. Each CSV row records the
maximum absolute errors across all 101 probabilities in both moments and
the mixed-state witness. The analytic calculation lies outside both timers.

Run `bash benchmarks/epyc_accelerated/stage.sh` from the repository root.
The resulting directory contains a minimal snapshot of the relevant
headers and sources. Submit the two-core smoke test first. It compiles
the binary used by both subsequent jobs. On an approved Slurm installation,
adapt the compiler module and partition in the staged scripts as needed.
Check completion and the PASS line of each log before using the results.
Copy the results directory next to `summary.py` and run `python summary.py`.
The 18-qubit case runs on the parallel allocation only. Individual pure
16-qubit serial timings are indicative and do not estimate variance.

A change of worker count can alter floating-point summation order. This
benchmark checks accuracy on a known product family and measures thread
scaling. It does not establish generic errors for arbitrary quantum states.

The staged Slurm run used the AMD EPYC 7H12, GCC 13.2.0, C++17,
`-O3 -march=znver2` and CPU binding to allocated cores. Each test uses
one Slurm task. Logged compute times exclude scheduling and compilation.
For a complete reproduction, run the generated scripts sequentially or
in parallel only after the smoke script has produced its binary.

## Measured scaling

| Input | 1 worker (s) | 32 workers (s) | 1 / 32 time ratio |
|---|---:|---:|---:|
| Mixed, 12 qubits | 0.17172 | 0.01159 | 14.82 |
| Mixed, 13 qubits | 0.74102 | 0.03183 | 23.28 |
| Pure, 16 qubits | 16.11380 | 0.58585 | 27.51 |
| Pure, 18 qubits | — | 9.30565 | — |

Each mixed case has five repetitions per worker count. The 16-qubit pure
case has one serial run and three parallel repeats. The 18-qubit case has
two parallel runs. The [summary](summary.csv) includes all trials from
the [raw data](results/) and the terminal scan timings. The largest
absolute witness deviation was below 7.11e-11. The measured ratios
compare two sizes of MagicQ's own thread pool. Scheduling variation
between the two Slurm allocations can affect them.

| Job | Purpose | Cores | Elapsed (s) |
|---|---|---:|---:|
| 2167963 | Build and smoke | 2 | 9 |
| 2167966 | Serial | 1 | 23 |
| 2167967 | Parallel | 32 | 23 |

All three jobs exited successfully. Total allocation was 777 core-seconds
or 0.21583 core-hours.
