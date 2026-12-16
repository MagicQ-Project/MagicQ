# Differentiable quantum magic

The optional `magicq.torch` module differentiates through dense quantum
circuits, local noise and Pauli moments using PyTorch. Choose the device
when you create your input. Measurements and gradients stay there.

Install MagicQ from this checkout with `python -m pip install '.[torch]'`.
For an accelerator, first install the [PyTorch build for your hardware](https://pytorch.org/get-started/locally/).

| Hardware | Tensor device | Precision |
| --- | --- | --- |
| CPU | `cpu` | Single or double |
| NVIDIA CUDA | `cuda` | Single or double |
| AMD ROCm | `cuda` on a HIP build | Single or double |
| Apple Metal | `mps` | Single |

ROCm uses PyTorch's CUDA-compatible API. Confirm that `torch.version.hip`
is set on AMD hardware. Leave `PYTORCH_ENABLE_MPS_FALLBACK` unset on
Apple hardware. Older PyTorch builds may lack individual Metal operators.
The Metal examples were tested with PyTorch 2.15 on an Apple M4.

## A trainable circuit

Prepare two qubits in the zero state. Rotate the low bit by an angle
`theta` and use it to control a flip of the other bit. Differentiate the
stabilizer Rényi entropy with respect to the angle.

```python
import torch
from magicq import torch as mq

device = "cpu"  # Set explicitly to "cuda" or "mps" for an accelerator.
dtype = torch.complex64 if device == "mps" else torch.complex128
psi = torch.tensor([1, 0, 0, 0], dtype=dtype, device=device)
theta = psi.real.new_tensor(0.74, requires_grad=True)
c, s = (theta / 2).cos(), (theta / 2).sin()
ry = torch.stack([c, -s, s, c]).reshape(2, 2).to(dtype)
cx = torch.eye(4, dtype=dtype, device=device)[[0, 3, 2, 1]]
out = mq.evolve(psi, [(ry, 0), (cx, [0, 1])])
entropy = mq.sre2(out)
print(entropy, torch.autograd.grad(entropy, theta, retain_graph=True)[0])
```

The CNOT is a Clifford gate, so the entropy is the same as after the
rotation alone. Check against
$M_2=-\log_2[1-\sin^2(2\theta)/4]$.
The first listed qubit is the least significant bit of a gate matrix.
Use `mq.apply_gate(psi, ry, 0)` for a single gate or set `repetitions`
in `evolve` to repeat a sequence. Both functions accept a density matrix
as well. Gates must share the state’s dtype and device.

## A differentiable noise channel

Keep the graph from the previous example. Replace the low bit by a
maximally mixed qubit with probability `p`. The other qubit retains
its reduced density matrix.

```python
p = psi.real.new_tensor(0.11, requires_grad=True)
rho = out[:, None] * out.conj()[None, :]
noisy = mq.depolarize(rho, 0, p)
witness = mq.witness2(noisy)
print(witness, torch.autograd.grad(witness, (theta, p)))
```

For purity $P$ and normalized fourth Pauli moment $F$, the order-two
witness is $\log_2(P^3/F)$. A positive value certifies magic. A
nonpositive result is inconclusive. `mq.moments(noisy).sre2` instead
reports $\log_2(P/F)$, which agrees with the entropy for pure inputs.

## Measurements at scale

Use `mq.fourth_moment(x)` when you only need $F$. Use
`mq.moments(x)` for `purity`, `fourth_moment`, `sre2`, `witness2`,
`weight_second` and `weight_fourth`. Weight bins run from zero through
the number of qubits. Both functions handle batches when you set
`kind="state"` for shape `(B, d)` or `kind="density"` for `(B, d, d)`.

For $d=2^n$, the calculation evaluates all $4^n$ coefficients. Hermiticity
makes each Walsh coefficient of an XOR diagonal purely real or purely
imaginary. Transforming the sum of real and imaginary parts preserves
both even powers. Small matrix products evaluate several butterfly
stages at once. The leading work grows as $O(n4^n)$.

Reduce `rows` to process fewer XOR diagonals at once. By default each
tile targets at most $2^{22}$ coefficients, with a minimum of one row.
Tiled gradients recompute intermediates in the backward pass. Each
temporary tile needs storage proportional to `B * rows * d`. A dense
mixed state still needs `B * d * d` entries. Validation synchronizes
and tests positivity using a diagonally shifted Cholesky factorization.
This cubic check tolerates roundoff at the input precision. Supply
`validate=False` only for previously verified inputs.

## Local gradients on an MPS

Use `magicq.torch_mps` for a local observable on a long open chain.
Start with the two gates above and place them at the center of a
64-site chain. The variables `psi`, `ry`, `cx` and `theta` are from
the trainable circuit example. Rebuild `ry` to start a fresh graph.

```python
from magicq import torch_mps as tm

zero = psi[:2].reshape(1, 2, 1)
chain = [zero] * 64
c, s = (theta / 2).cos(), (theta / 2).sin()
ry = torch.stack([c, -s, s, c]).reshape(2, 2).to(dtype)
chain = tm.apply_gate(chain, ry, 31)
chain = tm.apply_gate(chain, cx, [31, 32], max_bond=16)
block = tm.reduced(chain, [31, 32])
loss = mq.witness2(block)
print(loss, torch.autograd.grad(loss, theta)[0])
```

The pair is pure in this example, so the witness and its derivative
match the two-qubit entropy and derivative above. For a single site
or two arbitrary sites, `tm.local_witness2(chain, sites)` directly
contracts the block and returns its order-two witness. The first
site is the low bit of the result. Each site tensor has shape
`(left, 2, right)`, with boundary dimensions of one. Set
`requires_grad=True` on trainable leaf tensors. Site tensors may be
unnormalized. Each transfer rescales the environment and the final
density is normalized by its trace. At fixed bond dimension $D$,
the work is linear in chain length, with $O(D^3)$ work per site.

For a long trainable chain, pass `checkpoint=True` to `tm.reduced` or
`tm.local_witness2` to save memory. The forward pass keeps environment
boundaries and the backward pass recomputes each segment. To control
the segment length explicitly, try
`tm.local_witness2(chain, [31, 32], checkpoint=3)`. For $N$ sites at
uniform bond dimension $D$ and segment length $s$, transfer activations
during first-order differentiation scale as $O((N/s+s)D^2)$. The chain
itself and gradients for all its tensors still take $O(ND^2)$ storage.
Automatic sizing uses half the square root of the chain length, rounded
down to at least one site. The default `checkpoint=False` avoids replay.
With gradients disabled, both modes use the same contractions.

Gates act on one site or an adjacent pair. An exact pair update
with bonds $(d_l,d_m,d_r)$ uses bond $\min(2d_l,4d_m,2d_r)$.
The split carries physical indices through the bond or inserts
an identity factor. It does not differentiate singular vectors,
whose derivatives can be ill-defined at equal singular values.
The cost is bond growth, even when the true Schmidt rank is smaller.
`max_bond` raises before a pair update that would exceed this limit.
There is no adaptive truncation or SVD backward pass. The CuPy
DMRG, TDVP and CTMRG solvers remain outside this graph. For training
through the solvers themselves, see [differentiable DMRG and TDVP](TORCH_SWEEPS.md)
and [differentiable CTMRG](TORCH_CTM.md). Those modules require double precision.

## Reproducing device checks

Run the command matching the hardware. Each run checks device placement,
compares values and complex directional derivatives against double-precision
C++ finite differences, then reports synchronized forward-plus-backward
wall times as JSON lines.

```bash
python -m pytest -W error -q tests/python/test_torch.py tests/python/test_torch_mps.py
python benchmarks/torch_grad.py --device cpu --double --sizes 6 8 10 12
python benchmarks/torch_grad.py --device mps --sizes 6 8 10 12 13 --repeats 11
python benchmarks/torch_grad.py --device cuda --sizes 6 8 10 12
python benchmarks/torch_grad.py --device rocm --sizes 6 8 10 12
```

Each method warms up twice. The timing order alternates and excludes
input preparation, validation and host transfers. The independent
`torch_trace` reference recursively traces each qubit against the four
Pauli matrices in PyTorch. It runs through ten qubits by default.
The density tests stop at eight qubits by default. Change these limits
with `--max-reference` and `--max-mixed`. A ROCm run requires an
available accelerator and a HIP build.

For the MPS path, sweep the finite-difference step on a rotated
Bell pair with equal Schmidt values, then time all site gradients of
a 128-site chain. Substitute the desired device.

```bash
python benchmarks/torch_grad.py --device mps --step-sweep
python benchmarks/torch_grad.py --device mps --chain-sites 128 --chain-bonds 32 64 128 --repeats 5
```

The sweep reports device and double-precision central differences.
At very small steps, single-precision subtraction can lose most
significant digits. The chain test constructs random right-isometric
tensors, then filters the first retained site to keep the angle
gradient appreciable. The independent C++ check applies the same
filter directly to the reduced density. Timings include gradients
for every site tensor and the gate angle.

## Installation checks

Start with the [PyTorch selector](https://pytorch.org/get-started/locally/)
for the actual GPU. Install MagicQ and pytest in the same environment.
The differentiable tensor path has no CuPy dependency. Use
`python benchmarks/torch_grad.py --device rocm` for an AMD-only gradient
check. A CUDA build on NVIDIA cannot satisfy that request.

The full AMD acceptance command below also needs a HIP build of CuPy for the
chain and lattice solvers. Follow the [CuPy ROCm installation notes](https://docs.cupy.dev/en/stable/install.html#using-cupy-on-amd-gpu-experimental).
The NVIDIA extras in the project install CUDA wheels only. For ROCm builds
PyTorch uses its [CUDA-compatible API](https://docs.pytorch.org/docs/stable/notes/hip.html).

```sh
# Select one complete environment per invocation
python benchmarks/verify_accelerator.py metal
python benchmarks/verify_accelerator.py rocm
python benchmarks/verify_accelerator.py cuda12
python benchmarks/verify_accelerator.py cuda13 --torch
```

The CUDA checks require the wheel, locally loaded runtime and NVRTC major
versions to agree. The hardware checks precede the optional pytest tests.
A successful CPU test suite alone cannot qualify an accelerator.

## Gradients at large bond dimension

A closed left environment propagates as
$E'=\sum_s A_s^\dagger E A_s$. Let $G$ be the Hermitian part of the
incoming derivative. The reverse pass forms $U_s=A_sG$ once. For the
real Frobenius inner product the derivatives of this symmetrized transfer are

$$
\nabla_E L=\sum_s U_s A_s^\dagger .
$$

$$
\nabla_{A_s} L=(E+E^\dagger)U_s .
$$

The right transfer exchanges the virtual legs. This shares a product
between the two gradients. CUDA tensors with both bond dimensions at least
128 use this path during differentiation. Between two observed spins,
the four open ket and bra blocks need the general transfer since the
off-diagonal blocks need not be Hermitian.

Segment replay only repeats deterministic transfers. It performs no SVD,
resampling or ground-state optimization. For derivatives nested under
`torch.func`, the dense Walsh transform keeps factors local to the call.
Tiled dense transforms retain intermediate tensors under these transforms
because saved-tensor checkpoint hooks are unavailable there. Use ordinary
autograd for memory-limited replay.

To compare all site gradients with an independent exact contraction, run
`python benchmarks/bond_grad.py --device cuda --sites 48 --bond 1024`
with PyTorch and quimb installed. The
[benchmark notes](../benchmarks/BONDS.md) give the input and error checks.
