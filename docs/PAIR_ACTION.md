# Two-site Hamiltonian action

An inner DMRG eigensolver can apply the same effective Hamiltonian to
many trial vectors. This benchmark isolates that operation, including
the cost of setting it up at one bond. Full sweeps have additional
environment updates, Krylov reductions, orthogonalization and SVDs.

## Example

Install MagicQ from this checkout and quimb 1.16.0. Choose NumPy for a
small local check or CuPy for a GPU run. From the checkout root, run

```sh
python benchmarks/pair_action.py --backend numpy --bond 32 --channels 12 --repeat 3
python benchmarks/pair_action.py --backend cuda --bond 1024 --channels 5 --repeat 5
```

Use `--dtype float64` or `--dtype complex128` for one precision.
The default produces one JSON line for each precision. For a compatible
HIP build of CuPy, select the experimental `--backend rocm` path.

## Model

We take the two inner sites of a four-spin sum of Pauli strings.
Each MPO channel carries a pair of spin operators. With five channels
the pairs are $XX$, $YY$, $ZZ$, $XZ$ and $ZX$. The twelve-channel
variant adds $XI$, $IX$, $ZI$, $IZ$, $XX$, $YY$ and $ZZ$. Repeated
pairs have different outer operators. Every channel acts nontrivially
on the center. In real arithmetic the two imaginary factors of $YY$
are converted to real factors by transferring a phase between sites.

For a bond dimension $\chi$ the driver draws two independent sets of
dense Hermitian $\chi\times\chi$ matrices $L_g$ and $R_g$ with a fixed
seed. They stand in for the left and right environments. Such random
matrices need not arise from an optimized MPS. With the two spins fused
into a four-component index, the shared operation is

$$
Y_{asb} = \sum_{gijp} L_{gai} P_{gsp} X_{ipj} R_{gbj}.
$$

Here $P_g$ is the Kronecker product of the two spin operators. Right
multiplication uses the transpose of $R_g$ even for complex tensors.

- **Factored.** MagicQ compiles the MPO pair and applies the small
  physical matrix and the two virtual matrices separately. This keeps
  the large products at virtual dimension $\chi$.
- **Projected.** MagicQ projects each spin tensor into its environment
  and applies the ordinary local solver operator on a
  $2\chi\times2\chi$ center. It uses the standard size-dependent
  selection of packed, batched or streamed products.
- **quimb.** `array_contract` receives the same environments and the
  four-component spin operators. The path contracts the left and
  right virtual indices in turn, then sums the physical and channel
  indices. This gives the peer direct access to the factorization.

## Measurements

All methods share the input arrays. The trial starts with the resident
environments and center. Host MPO construction and preparation of the
peer's small spin matrices precede the trial. Timed setup includes
compiling the MagicQ pair, creating projections for the projected
path, or moving the peer spin matrices to the selected backend.
The default runs three applications per setup, controlled by `--iters`.
Each method reuses an identical trial vector so the output is easy to
check. Each timed interval is divided by the number of applications.
One warmup is discarded and method order rotates between trials. GPU
timings include current-stream synchronization at the end.

The driver requires the same precision and a relative output 2-norm
error below $10^{-11}$ against the projected result. It reports the
sample times, median, ratios to the factored time and incremental
peak live bytes. A separate trial uses a dedicated CuPy memory pool
or Python's `tracemalloc` on CPU. The peak includes setup buffers,
intermediates and the result. It excludes the resident input and
external library workspaces. The result describes this particular
Pauli-sum structure. Dense MPOs can follow a different contraction path.
