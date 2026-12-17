# Matched measurements on one NVIDIA L4

The recorded environment was Colab, NVIDIA L4 (23034 MiB), driver 580.82.07,
CUDA runtime 13.0, Python 3.13.18, NumPy 2.4.6, CuPy 14.0.1, quimb 1.16.0
and a local build of MagicQ 0.8.0. All comparisons use double precision.
Run from the repository root in a fresh environment. Keep measurements in a
separate directory so the archive stays intact.

```sh
root=$PWD
out=$(mktemp -d)
data="$root/benchmarks/data/regions/l4"
python -m pip install '.[cuda13]' 'numpy==2.4.6' 'cupy-cuda13x==14.0.1' 'quimb==1.16.0' threadpoolctl
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
```

## Full-state stabilizer entropy

Both packages read the same host vectors. Julia 1.12.4 used HadaMAG 0.1.0
at commit `68309e74b567c0ee71b80655153c09121c6dfd4e` with CUDA.jl 6.4.1.
The input to each timed call is on the host. Synchronization and transfer
of the result to the host are included. Python and Julia run separately.
Order effects may remain. The entropy uses logarithms to base two.

```sh
git clone https://github.com/bsc-quantic/HadaMAG.jl "$out/HadaMAG"
git -C "$out/HadaMAG" checkout --detach 68309e74b567c0ee71b80655153c09121c6dfd4e
julia --project="$out" -e 'using Pkg; Pkg.develop(path=ARGS[1]); Pkg.add(name="CUDA", version="6.4.1")' "$out/HadaMAG"
(
  cd "$out"
  python "$data/gpu_compare.py"
  julia --project=. "$data/matched.jl"
  python "$data/scale.py"
  julia --project=. "$data/large.jl"
  sha256sum -c "$data/inputs.sha256"
)
```

Each size through 18 qubits uses five normalized complex Gaussian vectors.
The generator seed is 70000 + 100 n + input index. Julia reads the raw
complex128 files produced by Python. The archived hashes identify these
files exactly. Other BLAS libraries can change the last bits of a norm.
Always generate the files once per experiment and share them across both
programs. The CuPy memory column records pool reservations, not peak usage.

Repeat zero is a warm-up for each input. The next three repeats through
16 qubits and one repeat for 17 and 18 enter the summary. Up to 16 qubits,
the HadaMAG driver first chooses from four batch and thread combinations
on a separate uniform vector. Larger sizes use batch 1024 and 256 threads.
The 19- and 20-qubit runs are single-call checks on input index zero.
The Python stress file gives the generator seed and the Julia file gives
the input index. These two sizes do not enter the timing summary.

## All subsystem masks

```sh
python benchmarks/regions_device.py --large > "$out/device-masks.csv"
```

Each random vector or density matrix uses the CPU implementation as a
reference. For products of encoded pairs at 10, 16 and 20 qubits, an
independent analytic formula checks every subset before and after local
depolarization. See [the CPU calculation](../epyc/). One table build is
shared by two profiles. The timer measures device work on resident input
and excludes copying the output for verification. These are correctness
checks. Do not combine them with the single-entropy timings above.

## Short intervals

The MagicQ call here runs on the Colab **CPU**. The other implementation
uses a quimb MPO, a batched contraction and either NumPy on that CPU or
CuPy on the L4. Both sides start with resident input tensors and finish
with the same four-column host array, including the MagicQ conversion time.
Each seed uses one warm-up and three timed trials with alternating order.
The table compares these specific routines. The adapter can be faster,
especially at larger bonds.

```sh
for backend in numpy cupy; do
  for depth in 2 4; do
    size=16384
    if [ "$depth" -eq 4 ]; then size=4096; fi
    python benchmarks/quimb_intervals.py --backend "$backend" --depth "$depth" \
      --sizes 32 128 512 1024 2048 "$size" > "$out/blocks-$backend-$depth.csv"
    python benchmarks/quimb_intervals.py --backend "$backend" --depth "$depth" \
      --sizes 65536 --lengths 3 > "$out/long-$backend-$depth.csv"
  done
done
```

The archived files append the long run without repeating the header.
The 65,536-site tests return 196,605 intervals per input. At this length
only width three fits the adapter workspace at both tested bonds. Each
comparison is between equivalent outputs. The density MPO is built
before timing and is the same for both methods.

## XXZ ground state

The open chain has 96 sites and anisotropy 0.75. Each solver runs six
sweeps at bond cap 64, with one warm-up and three timed trials. The
reference comes from independent TeNPy calculations with larger bond
caps. The checker reconstructs the energy density and compares all
nearest-neighbor density matrices with that reference. One Hamiltonian
is a test of the workflow, not an ensemble of independent instances.

```sh
ref=benchmarks/data/a100_07/xxz96.json
python benchmarks/chain_interacting.py run "$ref" --backend cuda > "$out/xxz-l4.jsonl"
python benchmarks/chain_interacting.py check "$ref" "$out/xxz-l4.jsonl"
python benchmarks/chain_interacting.py check "$ref" "$data/xxz-l4.jsonl"
```
