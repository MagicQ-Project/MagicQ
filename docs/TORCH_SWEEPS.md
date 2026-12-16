# Differentiating a spin-chain quench

A spin chain is prepared in the ground state of one Hamiltonian, then
evolved with another. Which coupling changes the measured magic most?
Use `magicq.torch_sweeps` to differentiate a local measurement through
both preparation and time evolution.

## First calculation

Install the [PyTorch build for your device](https://pytorch.org/get-started/locally/)
and this checkout. Use a CPU for the small example. For NVIDIA CUDA or
a PyTorch HIP build on AMD, choose `"cuda"`. The solver uses complex128
linear algebra, which excludes Apple Metal. The [single-precision local
measurement API](TORCH.md) is available separately on Metal.

The open spin-1/2 chain has unit exchange and an adjustable anisotropy.

$$
H(\Delta)=\sum_{j=0}^{N-2}(X_j X_{j+1}+Y_j Y_{j+1}+\Delta Z_j Z_{j+1})/4.
$$

The three parameters are the initial anisotropy, the final anisotropy
and the duration of each time step. Keep the same tensor in the
calculation so that PyTorch can trace its effect on the final state.

```python
import torch
import magicq as mq
from magicq import torch_sweeps as tn, torch_mps as tm

device = "cpu"
p = torch.tensor([0.73, 0.35, 0.05], dtype=torch.float64,
                 device=device, requires_grad=True)

def experiment(p):
    initial = mq.MPS.product("01010101")
    ground = tn.dmrg(tn.xxz(8, p[0]), initial, sweeps=2, max_bond=8)
    run = tn.tdvp(tn.xxz(8, p[1]), ground.state, p[2], steps=2, max_bond=8)
    return tm.local_witness2(run.state, [3, 4])

w = experiment(p)
gradient, = torch.autograd.grad(w, p)
print(w.item(), gradient.tolist())
```

The witness is about −2.3193. A negative value is inconclusive about
magic. Its three derivatives are approximately −0.1452, 0.0061 and
−0.0496. The last entry varies both steps together. For a derivative
with respect to total time use `dt = total_time / steps` in the call.

An independent check perturbs a parameter and repeats the *entire*
calculation, including the ground-state search.

```python
with torch.no_grad():
    shift = torch.zeros_like(p)
    shift[0] = 1e-5
    fd = (experiment(p + shift) - experiment(p - shift)) / (2 * shift[0])
    torch.testing.assert_close(gradient[0], fd, atol=1e-7, rtol=1e-6)
```

## Custom tensor input

Both solvers accept a native `OperatorMPO` or an open sequence of
PyTorch tensors. Use a tensor sequence for trainable Hamiltonians.
An MPO tensor has axes `(left, bra, ket, right)`, or the native packed
shape `(left, 4, right)` with index `bra + 2 * ket`. Keep the full MPO
Hermitian over the parameter range. Individual channels can be complex.

A native `MPS` supplies a constant initial state. For derivatives with
respect to the initial amplitudes, pass a sequence of PyTorch tensors
with axes `(left, 2, right)`. Both boundaries have bond dimension one.
The input is normalized and right-canonicalized. Tensor inputs must share
one device. A native state or MPO can be copied to that device. Never
convert a trainable parameter to a Python float inside the experiment.

- `ground.energy` is the last entry of `ground.sweep_energies`.
- `run.energies` includes the energy at time zero and after each step.
- Both results expose `state`, a tuple of differentiable MPS tensors.
  Pass it directly to `tm.reduced`, `tm.local_witness2` or another evolution.
- `largest_bond` includes the initial chain. `discarded_weight_sum`
  accumulates local truncation losses. These are diagnostics outside
  the gradient graph.

## Derivative conventions

[Two-site DMRG](https://doi.org/10.1103/PhysRevLett.69.2863) performs
a fixed number of sweeps. Each sweep traverses the chain in both
directions. The reverse pass follows the projected Hamiltonians, updates
to the environments and truncated states. At a local solve it uses
[implicit eigenvector differentiation](https://doi.org/10.1103/PhysRevB.101.245139).
For an isolated normalized eigenvector $v$ of a local Hermitian operator
$H$ with lowest energy $E$, write $P$ for the projector onto the orthogonal
complement of $v$. The adjoint $z$ of a vector gradient $g$ solves

$$
P(H-E)P z=-P g.
$$

Small local matrices use a spectral expansion. Above `dense_limit`
(default 256 center elements), the forward solve uses restarted Lanczos
with a small seeded perturbation. The adjoint uses projected conjugate
gradients. The response is defined for the isolated eigenpair reached
within `tolerance`. Krylov stopping decisions and the perturbation are
outside the derivative. A small residual does not establish that the
global ground state has been found. Check multiple initial states and
increase the number of sweeps before interpreting the response.

[Two-site TDVP](https://doi.org/10.1103/PhysRevB.94.165116) evolves each
pair forward for half a step and each overlapping one-site center in
reverse. The return sweep completes the symmetric step. A centered
Taylor polynomial approximates each exponential. The default order
is 14. A last-term norm of at least $10^{-11}$ raises an error.
This diagnostic does not bound time-discretization or truncation error.
Check the result again at half the step size with twice as many steps.
Set `checkpoint=True` to recompute the local polynomial intermediates
during the reverse pass and reduce saved activation memory.

## Stability

Only use a real, gauge-invariant loss such as an energy or a function
of a reduced density matrix. A component of an individual Schmidt
vector depends on an arbitrary basis choice. The custom reverse rules
support first derivatives.

At each split the solver keeps a Schmidt subspace. Its derivative
uses only gaps between retained and discarded singular values.
Equal singular values *inside* the retained space are allowed.
For a locally constant rank, the solver propagates the variation of the
subspace and all retained amplitudes. The rank decision itself is discrete.

- `cutoff` targets the relative discarded squared norm. `max_bond`
  bounds the number of retained directions. The cap can force more loss.
- A relative singular-value gap below about $10^{-9}$ groups neighboring
  directions. Keep the whole group when possible. The solver drops a
  group crossing the cap and raises if even the leading group cannot fit.
- A numerical rank floor of $10^{-14}$ times the largest singular value
  applies even at zero cutoff. Rank changes, level crossings and a vanishing
  local spectral gap can make the derivative unreliable or undefined.
  The dense solver rejects a degenerate local ground level. The iterative
  solver does not certify a gap.
- Verify gradients across several perturbation sizes and bond caps. An
  accurate derivative of a finite sweep schedule need not have converged
  to the thermodynamic response.

The [regression tests](../tests/python/test_torch_sweeps.py) check dense
four-site dynamics, real and imaginary perturbations of a boundary field
and a site tensor, repeated Schmidt values, and the matrix-free adjoint.
