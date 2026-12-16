# CPU Pauli-weight spectra

MagicQ accumulates the normalized second and fourth powers for each Pauli weight in one pass. The paired XOR transform now uses the radix-4 and radix-8 butterflies from the scalar fourth-moment kernel. It preserves the order of the Walsh coefficients so both powers enter the correct weight bin. This saves repeated state transforms when scanning independent local depolarization at the end of a circuit.

## Measurement time

Apple M4, macOS 26.3 arm64, Apple Clang 17.0.0, CMake Release, Python 3.14.2, NumPy 2.5.5 and Qiskit 2.6.3. Entries show median milliseconds over ten interleaved rounds, with one CPU worker per method. Each input was already prepared in the method's native format. The timed interval covers evaluation and materialization of both spectra from Python. It excludes initial state construction, validation and startup.

| Qubits | Input | MagicQ | NumPy | Qiskit |
|---:|:---|---:|---:|---:|
| 8 | Pure | **0.103** | 1.764 | 1.534 |
| 8 | Rank two | **0.101** | 1.711 | 1.466 |
| 10 | Pure | **1.451** | 47.218 | 30.133 |
| 10 | Rank two | **1.790** | 47.163 | 29.916 |
| 11 | Pure | **5.999** | 201.541 | — |
| 11 | Rank two | **8.883** | 199.123 | — |
| 12 | Pure | **25.095** | 849.687 | — |
| 12 | Rank two | **46.847** | 1057.534 | — |

The NumPy implementation uses [tensorized Pauli decomposition](https://arxiv.org/abs/2310.13421) with a precomputed weight table. Qiskit uses `SparsePauliOp.from_operator` with both cutoffs set to zero, followed by weight extraction and NumPy binning. Its measurements stop at ten qubits to limit the size of the Pauli table. Both comparison paths form a density matrix inside the timed interval for pure inputs. MagicQ can work directly from the vector. A rank-two input is a dense mixture of two independently sampled states with weights 0.7 and 0.3.

Across these specific implementations, the geometric mean of the median time ratios was 24.81 for NumPy over MagicQ across eight cases and 16.57 for Qiskit over MagicQ across four. Maximum absolute bin differences were 1.59e−14 for the second moment and 2.98e−17 for the fourth. These measurements concern this task on one machine. Decomposition APIs also compute information that the two histograms do not require. Performance of other methods, hardware or observables may differ.

## Regression check

With identical input hashes, two passes in opposite version order gave 20 warm rounds per case. The v0.2.0 calculation returns the fourth-power histogram and scalar purity. The development build also returns the second-power histogram. The median time ratio of v0.2.0 over the development build ranged from 1.32 to 1.63, with a geometric mean of 1.47. These timings reflect both the additional output and the new butterfly implementation. The host was shared with other applications, and the two passes show timing drift.

## Batch scaling

The second experiment compares a single native batch call with a persistent Python thread pool that maps single-worker MagicQ calls over the same vectors. Both have a budget of four workers. Each row reports the median of five warm calls. Mixed input validation, file I/O and accelerator transfers are outside this experiment.

| Qubits | Vectors | Batch (ms) | Python pool (ms) |
|---:|---:|---:|---:|
| 4 | 8192 | 2.127 | 55.220 |
| 8 | 64 | 2.027 | 2.091 |
| 10 | 16 | 7.016 | 6.973 |
| 12 | 4 | 28.736 | 28.833 |
| 12 | 2 | 25.199 | 25.856 |
| 14 | 4 | 960.174 | 965.718 |
| 16 | 1 | 4825.880 | — |

For short vectors, the native batch avoids thousands of Python calls. For larger vectors, both approaches spend most of their time in the same compiled kernel. The native call distributes work over rows when a batch contains multiple inputs, so a two-row batch uses at most two workers. A singleton uses parallelism over XOR masks. For the 16-qubit singleton, the purity differed from one by 1.78e−14 and the fourth moment differed from the separate scalar kernel by 3.22e−18. This is an internal consistency check. An external full decomposition at this size was outside the memory budget.

## Reproduction

Run these commands with the development Python package installed. The environment variables cap numerical libraries at one thread. The four-worker batch experiment explicitly controls its own workers.

```sh
export OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python benchmarks/weight_spectra.py > peers.csv
python benchmarks/batch_cpu.py > batch.csv
```

For the regression comparison, run `python benchmarks/weight_spectra.py --native-only` in separate environments for v0.2.0 and the development checkout. Use the same compiler flags, Python and NumPy in both. Run v0.2.0 then the development build before the peer benchmark and reverse that order afterwards. The archived files combine the output rows with a leading run label. A repeat count above one denotes the number of calls averaged within that round.

Raw measurements are available for the [peer experiment](data/apple/spectra_peers.csv), [version regression](data/apple/spectra_regression.csv) and [batch experiment](data/apple/weight_batch.csv).
