# Interacting spin chains

The [XXZ benchmark](../benchmarks/chain_interacting.py) tests ground-state
preparation on 96 spins with open boundaries. The extra interaction rules
out the free-fermion reference used for the [XX chain](ACCURACY_CHAIN.md).
The exchange is one and the anisotropy is 0.75. Each spin operator is half
the corresponding Pauli matrix.

$$
H = \sum_{j=1}^{95}\left(S^x_j S^x_{j+1} + S^y_j S^y_{j+1}
     + 0.75 S^z_j S^z_{j+1}\right).
$$

## Independent reference

The CPU calculation uses [TeNPy two-site DMRG](https://tenpy.readthedocs.io/en/latest/reference/tenpy.algorithms.dmrg.TwoSiteDMRGEngine.html)
with conserved total spin projection. An eight-site test checks every
two-spin density against direct diagonalization in the computational basis.
At 96 sites the script starts two fresh runs in opposite Néel states and
increases the bond cap. It exports **all 95 adjacent density matrices**
from each run. It checks their normalization, Hermiticity and positivity,
and compares the sum of bond energies with the MPO expectation value.

| CPU reference with TeNPy 1.1.1 | Actual peak bond | Sweeps | Total energy |
|---|---:|---:|---:|
| Down first | 96 | 8 | −38.959254842409 |
| Up first | 160 | 8 | −38.959254862892 |

The eight-site density check had a maximum entrywise error of
$3.22\times10^{-15}$. Between the two 96-site runs, the absolute difference
in energy per site was $2.13\times10^{-10}$ and the largest two-spin trace
distance was $5.59\times10^{-8}$. The script rejects reference drift above
one tenth of either benchmark tolerance. These are numerical stability
checks. They give no rigorous error bound for the 96-site ground state.

## GPU comparison

The two timed methods are MagicQ and **quimb DMRG2 with a CuPy adapter**.
Both begin with the same alternating product state, use real double precision,
and perform six full sweeps with bond cap 64. Each trial executes 1,140 local
updates. Both upload the input, solve the chain and return a host MPS.
The separate [GPU protocol](ACCURACY_CHAIN.md#same-device-dmrg) describes
their local solvers, CPU work and device checks. TeNPy supplies a reference
outside the timed region. It uses symmetry blocks and a higher bond cap.

A shared host calculation computes every neighboring density from each
returned MPS. In the basis $00,01,10,11$, the bond energy is

$$
e(\rho)=\operatorname{Re}\rho_{01,10}
+ \frac{0.75}{4}(\rho_{00,00}-\rho_{01,01}-\rho_{10,10}+\rho_{11,11}).
$$

Every run including warmup must match the **bond-160 reference** to
$10^{-7}$ in energy per site and $10^{-4}$ in trace distance on every bond.
The reference hash and all trial densities accompany the timing records.
The verifier recomputes both discrepancies before it prints the medians.
An implementation can meet both targets with different long-range correlations.

## Reproduction

Generate the reference on a CPU with NumPy and TeNPy 1.1.1. Copy the resulting
JSON file to the GPU workstation. To verify an existing timing log, use the
exact reference file from that run. The hash binds the log to its input.

```sh
python benchmarks/chain_interacting.py reference xxz96.json
```

On the GPU workstation install MagicQ, quimb 1.16.0 and a CuPy build
compatible with the runtime. The check command runs on CPU with NumPy.

```sh
python benchmarks/chain_interacting.py run xxz96.json --backend cuda > xxz96.jsonl
python benchmarks/chain_interacting.py check xxz96.json xxz96.jsonl
```
