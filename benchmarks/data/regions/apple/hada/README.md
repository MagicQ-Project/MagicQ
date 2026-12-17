# Pure-state stabilizer Rényi entropy on Apple M4

Each pair uses the same normalized complex Gaussian state. The observable is the
second stabilizer Rényi entropy of the entire state, in bits. Both methods use
double precision and one CPU worker. This comparison measures a single scalar
per state. It gives no direct timing for all subsets, noise scans or sampling.

## Measurement

- Apple M4, 16 GiB, arm64, macOS 26.3. The OS scheduled the worker without CPU
  pinning. The runs took place on a shared desktop. Other processes were
  active during the final two 16-qubit pairs. All inputs are retained.
  At 16 qubits the five times ranged from 5.52 to 17.48 s for MagicQ and
  19.26 to 51.03 s for HadaMAG. Use the 8–14 qubit series for performance
  comparisons and the 16-qubit data as an additional accuracy check.
- MagicQ 0.8.0 candidate, Apple Clang 17.0.0, CMake Release (`-O3 -DNDEBUG`),
  native C++ `-std::log2(magicq::fourth_moment(state, 1))`.
- [HadaMAG.jl 0.1.0](https://github.com/bsc-quantic/HadaMAG.jl/tree/68309e74b567c0ee71b80655153c09121c6dfd4e),
  Julia 1.12.4 with one worker and one BLAS thread,
  `SRE(state, 2; backend=:serial, progress=false)`. HadaMAG selected
  `BACKEND_JULIA` (Julia with LoopVectorization) on this machine.
  Its public call includes construction of the Gray table and a norm check.
  These timings do not characterize HadaMAG's native x86 transform.
- The stopwatch covers the warmed public calculation including temporary
  allocations. It excludes process startup, compilation, input preparation
  and disk I/O. Each combination of state and package starts in a fresh
  process. Execution order alternates with the size and seed.
- For 8–14 qubits each driver uses a timed warm-up to select 1–256 calls
  per batch, targeting 10 ms. Julia first performs an extra call for JIT
  compilation. Each CSV entry records the mean seconds per call in a batch.
  For 16 qubits each driver uses one warm-up and one timed call per state.
- The five seeds at each size are independent inputs. Take the median of
  each method's batches per input, then divide HadaMAG time by MagicQ time
  for that input. The reported ratio is the median of those five ratios.
  The minimum and maximum give the observed range across inputs.
- Both drivers return the fourth moment as `exp2(-entropy)` after timing.
  The paired driver recovers the entropy with `-log2` and requires agreement
  to within `1e-10` bits and an absolute HadaMAG norm discrepancy below
  `1e-9`. SHA-256 covers the full binary fixture. The existing file format
  stores two vectors and both drivers use the first one.

## Reproduction

Run from the repository root with CPython 3.14.2 and Julia 1.12.4 available.
The source and manifest checks in `paired.py` prevent silent changes to the peer.
The output paths below keep fresh timings separate from the recorded data.

```sh
set -e
out=$(mktemp -d)
p=benchmarks/data/regions/apple/hada
cmake -S . -B "$out/build" -DCMAKE_BUILD_TYPE=Release -DMAGICQ_BENCHMARKS=ON
cmake --build "$out/build" --target magicq_scalar_bench
git clone https://github.com/bsc-quantic/HadaMAG.jl "$out/HadaMAG"
git -C "$out/HadaMAG" checkout --detach 68309e74b567c0ee71b80655153c09121c6dfd4e
cp benchmarks/hadamag-manifest.toml "$out/HadaMAG/Manifest.toml"
julia --startup-file=no --project="$out/HadaMAG" -e 'using Pkg; Pkg.instantiate()'
python3 "$p/paired.py" "$out/build/magicq_scalar_bench" "$out/HadaMAG" > "$out/timings.csv"
python3 "$p/paired.py" "$out/build/magicq_scalar_bench" "$out/HadaMAG" \
    --qubits 16 --repeats 1 > "$out/timings16.csv"
python3 "$p/summarize.py" "$out"
```

Run `python3 benchmarks/data/regions/apple/hada/summarize.py` without arguments
to summarize the archived measurements.
