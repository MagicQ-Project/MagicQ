"""Independent forward and reverse checks for differentiable directional CTMRG."""

import numpy as np
import pytest

import magicq as mq
from magicq import torch as mt
from magicq import torch_ctm as tc


t = pytest.importorskip("torch")
devices = ["cpu"] + (["cuda"] if t.cuda.is_available() else [])


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("checkpoint", [False, True])
def test_indirect_magic_gradient(device, checkpoint):
    # The parameter acts only on the diagonally opposite site. Its effect
    # must travel through the projectors and the iterated environment.
    rng = np.random.default_rng(823)
    shape = (4, 2, 2, 2, 2, 2)
    cell = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    x = t.tensor(cell, device=device, requires_grad=True)
    r = tc.ctmrg(x, 2, 2, chi=7, iterations=3, checkpoint=checkpoint)
    assert r.density(0, 0).device == x.device
    assert r.largest_bond == 7 and r.iterations == 3
    assert r.min_relative_gap > 1e-5
    assert r.hermiticity_error < 1e-10 and r.min_eigenvalue > 0
    f = mt.witness2(r.density(0, 0))
    (g,) = t.autograd.grad(f, x)
    assert g.device == x.device and bool(t.isfinite(g).all())
    assert float(g[3].abs().max()) > 1e-4

    def independent(data):
        return mq.UnitCellIPEPS(2, 2, list(data)).ctmrg_density(0, 0, 7, 3, 0.0)

    ref = independent(cell)
    assert r.residual == pytest.approx(ref.residual, rel=1e-8, abs=1e-10)
    np.testing.assert_allclose(r.density(0, 0).detach().cpu().numpy(), ref.data, atol=2e-10, rtol=0)
    assert f.detach().item() == pytest.approx(mq.moments(ref.data).witness2, abs=2e-10)
    for phase in (1, 1j):
        v = np.zeros_like(cell)
        v[3] = phase * rng.normal(size=shape[1:])
        h = 2e-6
        plus = mq.moments(independent(cell + h * v).data).witness2
        minus = mq.moments(independent(cell - h * v).data).witness2
        expected = (plus - minus) / (2 * h)
        assert np.vdot(g.detach().cpu().numpy(), v).real == pytest.approx(
            expected, rel=5e-6, abs=3e-8
        )


@pytest.mark.parametrize("device", devices)
def test_exact_plaquette_gradient(device):
    # Four open bonds internal to a disconnected plaquette. The exact
    # tensor-network derivative includes the entire virtual environment.
    rng = np.random.default_rng(42)
    shapes = [(1, 1, 2, 2, 2), (1, 2, 2, 1, 2), (2, 1, 1, 2, 2), (2, 2, 1, 1, 2)]
    tensors = [
        t.tensor(rng.normal(size=s) + 1j * rng.normal(size=s), device=device, requires_grad=True)
        for s in shapes
    ]
    solved = tc.ctmrg(tensors, 2, 2, chi=8, iterations=4)
    assert solved.largest_bond == 4
    psi = t.einsum("abp,bcq,adr,cds->pqrs", *(a.squeeze() for a in tensors))
    u = psi.movedim(1, 0).reshape(2, -1)
    exact = u @ u.mH / t.linalg.vector_norm(u).square()
    t.testing.assert_close(solved.density(0, 1), exact, rtol=0, atol=1e-11)
    actual = t.autograd.grad(mt.witness2(solved.density(0, 1)), tensors)
    reference = t.autograd.grad(mt.witness2(exact), tensors)
    for grad, target in zip(actual, reference):
        t.testing.assert_close(grad, target, rtol=1e-9, atol=1e-11)


@pytest.mark.parametrize("m,n", [(4, 4), (4, 6), (6, 4)])
def test_multiplets_and_null_modes(m, n):
    # Repeated retained values and a zero singular value. Probe all
    # gauge-invariant pairings, including rectangular null complements.
    matrix = t.zeros((m, n), dtype=t.float64)
    matrix[0, 0] = matrix[1, 1] = 2.0
    matrix[2, 2] = 0.5

    def pairs(x):
        with t.no_grad():
            u, s, vh = t.linalg.svd(x, full_matrices=False)
        a, b = tc._factor_op()(x, u, s, vh.mT, 2)
        return a @ b.T, a @ a.T, b @ b.T

    assert t.autograd.gradcheck(pairs, (matrix.requires_grad_(),))


def test_degenerate_cut_and_tied_input():
    # Retain both equally weighted ferromagnetic sectors or reject the split.
    ghz = t.zeros(2, 2, 2, 2, 2, dtype=t.float64)
    ghz[0, 0, 0, 0, 0] = ghz[1, 1, 1, 1, 1] = 1
    with pytest.raises(ValueError, match="degenerate"):
        tc.ctmrg([ghz.requires_grad_()], chi=1, iterations=2)
    out = tc.ctmrg([ghz, ghz], rows=1, cols=2, chi=2, iterations=2)
    value = out.density(0, 0)[0, 0].real
    assert value.detach().item() == pytest.approx(0.5)
    (grad,) = t.autograd.grad(value, ghz)
    # After two sweeps a 5 by 5 patch contributes. Each spin favors
    # the all-zero branch by one squared amplitude.
    assert grad[0, 0, 0, 0, 0].item() == pytest.approx(25 / 2)
    assert grad[1, 1, 1, 1, 1].item() == pytest.approx(-25 / 2)


def test_limits():
    site = t.ones(1, 1, 1, 1, 2, dtype=t.float64)
    with pytest.raises(ValueError):
        tc.ctmrg([site], rows=2)
    with pytest.raises(ValueError):
        tc.ctmrg([site], iterations=0)
    with pytest.raises(ValueError):
        tc.ctmrg([site.expand(2, 1, 1, 1, 2)])
    with pytest.raises(TypeError):
        tc.ctmrg([site.float()])
    with pytest.raises(ValueError):
        tc.ctmrg([site * 0])
    with pytest.raises(MemoryError):
        tc.ctmrg([site], workspace_bytes=1)
    with pytest.raises(IndexError):
        tc.ctmrg([site]).density(1, 0)
    with pytest.raises(RuntimeError, match="first derivatives"):
        value = tc.ctmrg([site.requires_grad_()]).density(0, 0)[0, 0].real
        t.autograd.grad(value, site, create_graph=True)


def _ising_reference(k):
    # Independent derivative of the infinite square Ising correlation.
    # Integrate K(m) and its derivative together by Gauss-Legendre quadrature.
    q = np.tanh(2 * k)
    m = 4 * q**2 * (1 - q**2)
    x, w = np.polynomial.legendre.leggauss(96)
    sin2 = np.sin((x + 1) * np.pi / 4) ** 2
    integral = 0.5 * w @ (1 - m * sin2) ** -0.5
    derivative = 0.25 * w @ (sin2 * (1 - m * sin2) ** -1.5)
    bond = (1 + (2 * q**2 - 1) * integral) / (2 * q)
    slope = 4 * q * integral + (2 * q**2 - 1) * derivative * 8 * q * (1 - 2 * q**2)
    return bond, (slope - 2 * bond) * (1 - q**2) / q


@pytest.mark.parametrize("device", devices)
def test_infinite_ising_response(device):
    # The physical index encodes a spin and its left neighbor. The scalar
    # k enters every bond of the infinite lattice, including the environment.
    x = t.tensor(0.28, dtype=t.float64, device=device, requires_grad=True)
    up, left, spin = t.tensor(np.indices((2, 2, 2)).reshape(3, -1), device=device)
    a = x.new_zeros((2, 2, 2, 2, 4))
    a[up, left, spin, spin, 2 * spin + left] = (x * (1 - 2 * spin) * (1 - up - left)).exp()
    result = tc.ctmrg([a], chi=16, iterations=16)
    corr = result.density(0, 0).real.diagonal() @ x.new_tensor([1, -1, -1, 1])
    (slope,) = t.autograd.grad(corr, x)
    bond, derivative = _ising_reference(0.28)
    assert corr.item() == pytest.approx(bond, rel=0, abs=2e-10)
    assert slope.item() == pytest.approx(derivative, rel=0, abs=1e-7)
