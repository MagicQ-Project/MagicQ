# CPU scaling checks

The runs used an AMD EPYC 7H12 on a shared Linux node, GCC 13.2.0, a
CMake Release build and double precision. Scripts live under [hpc](../../../../hpc/).
The environment file is specific to the cluster. On other systems, use a
local Release build and run the benchmark executables directly.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DMAGICQ_SHARED=ON
cmake --build build --target magicq -j 4
for p in dense chain encoded; do
  c++ -O3 -std=c++17 -Iinclude -Isrc benchmarks/regions_$p.cpp \
    -Lbuild -lmagicq -Wl,-rpath,"$PWD/build" -pthread -o "build/$p"
done
build/dense rank2 8 1941 3 4
build/chain 32 4 2 1941 3 3
build/encoded 5 4
```

## Dense inputs

Use seeds 1941–1945. The standard and large runs each use one warm-up
and alternate order by input and timed repeat. The 19-qubit run is a
single cold check with seed 1941. An earlier warm run did not finish
within its allocation. It supplied no 19-qubit measurement.

| File | Input | CPU workers | Timed pairs per input |
|---|---|---:|---:|
| dense.csv | Pure 8, 12, 14 or rank two 10, 12, 13 | 16 | 3 |
| dense.csv | Pure 16 | 16 | 2 |
| dense.csv | Pure 17, 18 | 16 | 1 |
| dense_large.csv | Rank two 14, 15, 16 | 64 | 1 |
| dense_limit.csv | Pure 19 | 32 | 1 |

The scripts are `regions-dense.sbatch`, `regions-large.sbatch` and
`regions-limit.sbatch`. The independent Gaussian vectors of a rank-two
mixture are combined into an explicit complex matrix. At 16 qubits
this matrix takes 64 GiB. The two timers exclude input preparation.
Each includes the transform, grouping, subset sums and construction
of every row. Both use the same radix-eight butterflies. Peak RSS
covers the entire process and both methods. The full transform has
a different memory access pattern, so the time ratio need not equal
the ratio of operation counts.

## Open chains

Run `regions-chain.sbatch`, `regions-long.sbatch` and `regions-million.sbatch`
after the build. Each seed uses a separate single-worker process.
Chain preparation and the projection pass have their own timers. Each
line includes all nonempty intervals up to the specified length. The
reference traces the exterior once per direction and calls the public
prefix routine on a window starting at every site. The program compares
four fields on every output. It also independently reduces nine blocks
at the two edges and in the middle, of lengths one to three. This second
check includes the projection probability and the unnormalized margin.

The largest input has 1,048,576 sites, depth two, maximum MPO bond four
and maximum length seven. It produces 7,340,011 intervals. It tests
linear growth in chain length at fixed width and bond. It does not test
high entanglement, exhaustive arbitrary subsets or million-site open
system time evolution.

## Analytic validation

`regions-encoded.sbatch` evaluates the state from pairing each site in
the first half with its counterpart in the second half. Prepare the
first site of each pair with H followed by T and apply CNOT across
the halves. A mask containing neither member contributes one to both
moments. A split pair contributes one half to each. Including both
members gives purity (1 + 3q²)/4 and fourth moment (1 + 2q⁴)/4,
where q is the product of the two local depolarization retention factors.
The two profiles reuse the same support table. All four reported fields
are checked for every mask. These timings validate scale only.
