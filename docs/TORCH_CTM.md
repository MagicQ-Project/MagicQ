# Differentiable CTMRG

A local measurement on an infinite lattice can depend on every tensor
in its repeating cell. `magicq.torch_ctm.ctmrg` differentiates that
dependence through a specified number of directional CTMRG sweeps. The
initial environment, four directional moves per sweep, truncation
projectors, normalized corners and final density contractions all enter
the calculation.

## A local magic gradient

Install the [PyTorch build for your device](https://pytorch.org/get-started/locally/)
and MagicQ. Use `"cpu"` for the example below, or `"cuda"` for a CUDA or
experimental HIP build of PyTorch. The solver uses double precision.

```python
import torch
from magicq import torch as mt
from magicq import torch_ctm

g = torch.Generator().manual_seed(823)
base = torch.randn(4, 2, 2, 2, 2, 2, dtype=torch.complex128, generator=g)
device = "cpu"
cell = base.to(device).requires_grad_()
result = torch_ctm.ctmrg(cell, rows=2, cols=2, chi=7, iterations=3)
value = mt.witness2(result.density(0, 0))
(grad,) = torch.autograd.grad(value, cell)
print(value.item(), grad[3].norm().item(), result.min_relative_gap)
```

The four tensors represent a periodic square, listed row by row. Each
site has legs in the order up, left, down, right, physical. For unequal
dimensions, supply a list of rank-five tensors. Horizontal and vertical
bonds must match their neighbors, including across cell boundaries.
Pass `[a]` for a single-site cell. Reusing a tensor at several sites
sums the corresponding contributions to its gradient.

The example gives a witness near −1.828 and a gradient norm of about
0.181 on the opposite site with PyTorch 2.15 on CPU. A negative witness
is inconclusive. The nonzero derivative on site three comes entirely
from the environment around site zero. The number of sweeps here is
small so that the example runs quickly.

## Numerical controls

- `iterations` fixes the number of sweeps. Differentiation follows this
  finite calculation. To study a stationary state, increase the sweep
  count and check **both** the observable and its derivative. The
  `residual` is the maximum change in normalized corner spectra in the
  last sweep, starting from zero for the first diagnostic. A small
  spectral change alone cannot certify the derivative.
- `chi` bounds the retained rank. Each cut keeps singular values larger
  than `svd_rtol` times the largest one, up to this cap. The default
  `svd_rtol=1e-8` is deliberately more conservative than the
  [forward solver](GPU_CTM.md). Very small retained values can amplify
  roundoff severely during reverse mode, even when local densities
  look converged. Check the sensitivity to both parameters.
- `min_relative_gap` is the smallest relative separation between the
  last kept and first discarded singular values. The default diagnostic
  is one when every cut retains its full spectrum. A split at a gap of
  at most $10^{-10}$ raises an error when differentiating. Adjust the
  rank to keep the full multiplet. At a change of numerical rank the
  derivative may be discontinuous. The integer rank decision has no
  gradient.
- Inspect `hermiticity_error` before symmetrization and
  `min_eigenvalue` after trace normalization. An indefinite local
  density can signal a poor environment. Increase the rank or check
  convergence before using its magic witness.
- `checkpoint=True` recomputes each sweep during the reverse pass to
  reduce saved intermediates. The default 1 GiB `workspace_bytes`
  guard estimates forward arrays. Allow additional memory for
  gradients, the autograd graph, cached allocations and SVD workspaces.

Use a real scalar objective. For complex inputs a directional derivative
is the real part of the Hermitian inner product of the returned gradient
with the perturbation. Only first derivatives are supported. The function
returns one density per site on the input device. Diagnostics are detached.

## Projector derivative

The [directional contraction](GPU_CTM.md) uses a Hermitian basis on
each doubled leg. This makes each cut matrix real even for complex site
tensors. Let the thin decomposition of a cut be

$$
M = U S V^T .
$$

The projectors use two balanced factors, retaining the first $r$ modes.

$$
X = U_r S_r^{-1/2} .
$$

$$
Y = V_r S_r^{-1/2} .
$$

A common right rotation of these two factors cancels in the contracted
bond. This freedom removes divisions by differences of equal singular
values *within* the retained subspace. For context on gauge freedom
and truncated derivatives, see [Francuz, Schuch and Vanhecke](https://doi.org/10.1103/PhysRevResearch.7.013237).

Here is the differential used by MagicQ. Write $E$ for the perturbation
in singular coordinates.

$$
E = U^T (dM) V .
$$

For retained $i,j$ write $h_i$ for the square root of $s_i$. Choosing
zero common infinitesimal rotation leaves a symmetric term

$$
B_{ij} = -\frac{E_{ij}+E_{ji}}{2 h_i h_j(h_i+h_j)}
$$

and a relative rotation term

$$
C_{ij} = \frac{E_{ij}-E_{ji}}{2 h_j(s_i+s_j)} .
$$

The retained rows of $U^T dX$ are $B+C$, and those of $V^T dY$ are
$B-C$. For discarded $i$ and retained $j$, the cross terms are

$$
(U^T dX)_{ij} = \frac{s_j E_{ij}+s_i E_{ji}}{h_j(s_j^2-s_i^2)} .
$$

$$
(V^T dY)_{ij} = \frac{s_i E_{ij}+s_j E_{ji}}{h_j(s_j^2-s_i^2)} .
$$

A rectangular cut also has an orthogonal complement. For a tall cut,
the missing part of $dX$ is $(I-UU^T)(dM)V_r S_r^{-3/2}$. Transpose
the problem for a wide cut. The custom reverse pass applies the adjoint
of these expressions. It includes discarded directions without
differentiating rotations between discarded vectors.

## Independent checks

Run `python -m pytest -q tests/python/test_torch_ctm.py` from the source
tree with the installed package. The tests compare real and imaginary
perturbations on a distinct site to the C++ solver, check all entries of
a four-spin plaquette gradient by direct contraction, and probe repeated
singular values and rectangular null spaces.

The infinite-lattice control uses the zero-field square Ising model. Its
local physical index records a spin and its left neighbor. At dimensionless
coupling 0.28 their correlation is approximately 0.3214665109, with
derivative 1.4907623410. The test differentiates the elliptic integral
of the [exact Ising energy](https://doi.org/10.1103/PhysRev.65.117) under
the integral sign using independent quadrature. This checks the response
of an infinite, connected tensor network to a shared parameter.
