# DMRG through bond dimension 2048

A bond cap gives only an upper bound on the rank of an MPS. This
benchmark starts at half the target rank, runs two-site DMRG over the full
chain, and checks the returned state against an independent solution.

## Run

Install the checkout and, on a GPU, the matching CuPy build. Run from the
repository root. Start with a small CPU check before scaling to the GPU.

```bash
python benchmarks/bond_dmrg.py --backend numpy --pairs 5
python benchmarks/bond_dmrg.py --backend cuda --pairs 9
python benchmarks/bond_dmrg.py --backend cuda --pairs 10 --repeat 4
```

Use `--backend rocm` with a HIP build of CuPy. A mismatched runtime fails the
run. Each command emits JSON lines. A failed numerical check exits nonzero.

| Pairs | Sites | Initial rank | Required final rank | Exact energy |
| ---: | ---: | ---: | ---: | ---: |
| 5 | 10 | 16 | 32 | −10 |
| 9 | 18 | 256 | 512 | −18 |
| 10 | 20 | 512 | 1024 | −20 |
| 11 | 22 | 1024 | 2048 | −22 |

## Full-chain GPU benchmark

Run the two variants in separate processes so each starts with a
fresh memory pool. In Colab, use a GPU runtime with a matching CuPy
installation. Enter the project directory and place `%%bash` on the first
line of a code cell before the following commands.

```bash
set -e
export OPENBLAS_NUM_THREADS=2
python -u benchmarks/bond_dmrg.py --backend cuda --pairs 11 --real --repeat 4 --profile >real2048.jsonl
python -u benchmarks/bond_dmrg.py --backend cuda --pairs 11 --repeat 4 --profile >complex2048.jsonl
python benchmarks/bond_report.py real2048.jsonl complex2048.jsonl
```

Each command with `--repeat 4 --profile` makes five independent solves.
The first warms up the device. The middle three supply the median.
The fifth records allocations, device events and the shape and precision
of each SVD. All five solves must pass the independent state check.
With the default `--sweeps 1`, each solve visits every bond in both
directions. For 22 sites this gives 42 two-site splits, including a
$2048\times 2048$ center split on each pass.

For a shorter validation run, use `--repeat 1 --profile` and pass
`--functional` to `bond_report.py`. This checks one ordinary solve and
one instrumented solve. The report omits timing statistics in this mode.
The validator runs without GPU libraries and can check saved records offline.

## Model

Number the sites from zero. Each of the $m$ spins in the left half couples
to its mirror in the right half via Pauli operators.

$$
H = -\sum_{i=0}^{m-1}\left(X_i X_{2m-1-i} + Z_i Z_{2m-1-i}\right).
$$

The unique minimum of each commuting pair is the simultaneous positive
eigenstate of $XX$ and $ZZ$, with energy $-2$. The exact ground state is
therefore a product of Bell pairs crossing the central cut. In the chain
basis, set $\chi=2^m$. The ground state has the form

$$
|g\rangle = \frac{1}{\sqrt{\chi}}\sum_{b=0}^{\chi-1}|b\rangle
             |\operatorname{reverse}_m(b)\rangle.
$$

Here the reversal acts on all $m$ bits, including leading zeros. Every
central Schmidt coefficient equals $1/\sqrt{\chi}$. At eleven pairs, a
rank-1024 state can achieve at most one half of the target fidelity.

The center starts in $|00\rangle$. Every other pair starts in
$0.8|00\rangle+0.6i|11\rangle$. At eleven pairs this gives energy $-11$
and squared overlap $1/2048$ with the exact state. The benchmark checks
both values before invoking the ordinary MPO solver. The solver receives
only the MPO, initial MPS and numerical controls. It gets no reference
amplitudes or specialized pair update.

## Accuracy

After the sweep a CPU check contracts both halves of the MPS separately.
Their matrix product gives all $2^{2m}$ amplitudes. At 22 sites this is
4,194,304 entries. The check keeps double precision and uses real storage
only when every imaginary entry is exactly zero. Flipping both mirror
bits evaluates $XX$ and their parity gives the sign of $ZZ$. This
bypasses the solver's MPO contractions and local Ritz diagnostics. For
the normalized result $|x\rangle$, define the phase-aligned distance

$$
\delta = \left\|x-e^{i\arg\langle g|x\rangle}g\right\|_2 .
$$

Reshaping at the center turns this vector distance into a matrix Frobenius
norm. It bounds the matrix spectral norm, so the smallest singular value
of the returned state is at least $1/\sqrt{\chi}-\delta$. The reported
`min_schmidt_lower_bound` uses this numerical test. A positive value rules
out a padded rank-deficient output up to floating-point errors.

A trial passes only with the requested final center dimension, a positive
Schmidt bound, norm error below $10^{-9}$, absolute energy error and
solver-to-oracle disagreement below $10^{-9}$, and both $\delta$ and
$\|(H+2m)x\|_2$ below $10^{-8}$. The default sweep makes one forward and
one backward pass. The independent check can certify this result before
the solver has a second sweep for estimating energy changes.

## Matched real arithmetic

To test the real fast path, use the same alternate seed in both runs.

```bash
python benchmarks/bond_dmrg.py --backend cuda --pairs 10 --real --repeat 4
python benchmarks/bond_dmrg.py --backend cuda --pairs 10 --real --force-complex --repeat 4
```

Both commands set each outer pair to $0.96|00\rangle+0.28|11\rangle$.
The first allows real FP64 contractions and the second forces complex128.
Check the emitted `controls.real_if_possible` field before comparing.
The default complex seed defines a different initial state. Comparing
`--real` with the default run therefore mixes the effects of the seed
and the arithmetic. The `split_shapes` records expose the precision of
each profiled split.

## Measurement boundaries

The synchronized wall time covers a complete solver call including
environment construction, MPO transfer, local solves, SVD splits and final
energy. Preparing the input MPS, copying the output for validation and
checking the dense oracle are outside the timer. Repeats start from the
same seed. Report the first call separately from the median of later calls.
Record the checkout revision and device alongside the JSON.

`pool_reserved_after_bytes` is CuPy's default memory pool reservation on
return. It includes cached blocks and excludes allocations outside the
pool. Measuring peak device memory requires a separate device trace.

The pair structure gives an exactly solvable, highly entangled stress test.
The largest bonds occur near the center and the initial state is already
entangled. These timings do not predict convergence from a product state
or sustained costs on long chains with many large bonds. Use the
[open-chain benchmark](ACCURACY_CHAIN.md) for comparisons on a separate
model at common accuracy targets.

## Memory accounting

Use `--profile` to make one additional solve after the ordinary timed
calls. The probe records the high-water mark of live allocations in the
default CuPy pool, including the resident input, and records the initial
level separately. The number excludes external library allocations.
CUDA events bracket each effective-Hamiltonian action and SVD on the
current stream. The two sums leave out environment updates, orthogonalization,
control decisions and other work. The extra solve is independently checked
and excluded from the wall-time median.

For the isolated two-site action, the center has shape
$(2\chi,2\chi)$. With five MPO channels and $\chi=1024$, a single real
matrix occupies 32 MiB. Streaming one channel at a time uses one such
temporary plus the output on CUDA. The second matrix product adds each
channel directly to the output.

```sh
python benchmarks/dmrg_kernel.py --backend cuda --bond 1024 --quimb
python benchmarks/bond_workspace.py --bond 2048 --mib 384
```

The second command limits the CuPy memory pool for new intermediates and
the output. The five left factors, five right factors, center tensor and
reference checks are outside that pool. In double precision those 11 input
matrices alone require 1,408 MiB at bond 2048. It compares the output
against 256 bilinear projections computed in a different order. This is
a single local action. The [0.6 measurements](../benchmarks/BONDS.md)
cover full sweeps up to rank 1024. The scripts above extend that test to
rank 2048.
