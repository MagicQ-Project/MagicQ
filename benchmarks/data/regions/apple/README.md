## Dense region scans on Apple M4

These measurements use the MagicQ 0.8.0 candidate, Apple M4 (arm64, 16 GB), macOS 26.3, Apple Clang 17.0.0, CMake 4.2, Python 3.14.2, NumPy 2.5.5 and nanobind 3.1.0. Both programs used a single computational worker, double precision and a Release build on a shared laptop. The timings include allocation of the results. They are internal comparisons on identical inputs, with no external software baseline.

### Paired and full transforms

Run from the source root. This example uses a shared library on macOS. The `-Isrc` flag selects the same accelerated Walsh butterflies for the two implementations.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DMAGICQ_SHARED=ON -DMAGICQ_PYTHON=ON
cmake --build build --target _core -j 2
c++ -O3 -DNDEBUG -std=c++17 -Iinclude -Isrc benchmarks/regions_dense.cpp \
  -Lbuild -lmagicq -Wl,-rpath,"$PWD/build" -pthread -o build/regions_dense
build/regions_dense state 14 9340 3 1
```

The rows of `dense.csv` cover the following inputs.

| Kind | Qubits | Distribution |
| --- | --- | --- |
| state | 6, 7, 8, 10, 12, 14 | Normalized complex Gaussian vector |
| rank2 | 6, 7, 8, 10, 12 | Equal mixture of two independent vectors |
| full | 6, 7, 8 | Equal mixture of as many independent vectors as the Hilbert dimension |

Each combination used seeds 9340 through 9344, one process per input, one warmup per path, then three measured pairs in alternating order. The first measured path also alternates by seed. Each path accumulates both powers by exact support, performs the same subset transform and returns all masks. The full path retains the redundant Hermitian partners in the Walsh transform. The reported errors take the maximum absolute deviation over all masks and the four fields (purity, fourth moment, SRE2, W2). Each run aborts if this exceeds 1e-10.

Up to seven qubits, additional columns give an independent partial trace plus transform per subset, and a four-profile depolarization scan. At larger sizes those columns are empty. Density construction for the direct small-system comparisons is outside the timer. The random-number sequence for a C++ normal distribution may vary across standard libraries.

### Heterogeneous terminal noise

```sh
PYTHONPATH=build/python python benchmarks/regions_scan.py \
  --sizes 9 10 11 12 --profiles 5 100 --seeds 9340 9341 9342 9343 9344 --threads 1
```

In `scan.csv`, each row compares a complete scan on one rank-two density matrix. NumPy generates the inputs independently of the native program. Each path first runs one warmup setting. The order of the two timed paths alternates with qubit count, seed and scan size. Only one timing is taken per scan and seed. The cached time includes setup, then one weighted subset transform per noise profile. The explicit time includes a copy of the original matrix, application of every local channel and a new paired subsystem calculation at each setting. Both paths return every subset in Python. Validation and random input generation are outside the timed calls. The same 1e-10 check covers every setting and mask.

For a paired time ratio, divide the median baseline time by the median optimized time **within each input seed**, then summarize across the five seeds. A ratio above one favors the optimized calculation. The scan comparison measures reuse across terminal channels. It does not apply to noise followed by additional gates.

### Interval moments on noisy density MPOs

```sh
PYTHONPATH=build/python python benchmarks/quimb_intervals.py --backend numpy --depth 2
PYTHONPATH=build/python python benchmarks/quimb_intervals.py --backend numpy --depth 4
```

The quimb comparison uses a separate environment with quimb 1.16.0, NumPy 2.3.5 and threadpoolctl 3.8.0 for both paths. The two files are `quimb.csv` and `quimb_depth4.csv`, respectively. Input chains contain 32, 64, 128 or 256 sites and local rotations followed by alternating nearest-neighbor CNOTs, then independent depolarization with probability 0.03. Depths 2 and 4 yield maximum MPO bonds 4 and 16. The same complex128 tensors feed both algorithms. The two quimb inputs are a batch of MPO sites and the Pauli basis. A quimb tensor contraction converts the sites to Pauli transfer matrices. NumPy caches the exterior traces and contracts all left endpoints together. Keeping the Pauli labels explicit makes this adapter suitable for short windows.

Each pair of timings covers all nonempty intervals of up to 3 or 5 sites. Inputs are resident. Preparing the state and packing the MPO into the two input formats are outside the timer. Both paths include contraction and construction of the same four-column NumPy result. The equal-output ratio uses `quimb_s / magicq_array_s`. The additional `magicq_s` column measures the native list output alone. Seeds 9430 to 9434 each have one warmup pair and three measured pairs with alternating order. All four columns on all intervals must agree to within 1e-10. These measurements compare a specific independent adapter against the MagicQ interval method. This is a CPU-only dataset.

The longer run in `quimb_long.csv` uses the same seeds, instrumentation and timing order at depth 2 for chains of 512, 1,024 and 2,048 sites. Run it with the following command.

```sh
PYTHONPATH=build/python python benchmarks/quimb_intervals.py --backend numpy --depth 2 --sizes 512 1024 2048 --lengths 5
```

These are fixed-width windows on long chains, with maximum MPO bond 4. The largest case covers 10,230 contiguous intervals up to five sites.

The separate `scale.csv` is a cold single-process check at 65,536 sites
with maximum length 16, depth 2 and seed 20261218. A build was active on
the laptop. Use this row only for the size and numerical checks.
