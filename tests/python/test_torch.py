"""Independent C++ values and physical tangent derivatives on available devices."""

from __future__ import annotations

import numpy as np
import pytest
from pauli_oracle import random_amplitudes, random_density

import magicq
from magicq import torch as mq

t = pytest.importorskip("torch")
devices = ["cpu"]
if t.backends.mps.is_available():
    devices.append("mps")
if t.cuda.is_available():
    devices.append("cuda")


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("n,rows", [(2, 1), (6, 13), (7, None)])
def test_tensor_batch(rng, device, mixed, n, rows):
    draw = random_density if mixed else random_amplitudes
    batch = np.stack([draw(n, rng), draw(n, rng)])
    ref = [magicq.moments(a) for a in batch]
    dtype = t.complex64 if device == "mps" else t.complex128
    x = t.tensor(batch, device=device, dtype=dtype, requires_grad=True)
    kind = "density" if mixed else "state"
    result = mq.moments(x, kind=kind, rows=rows)
    tol = 4e-5 if device == "mps" else 1e-10
    for field in vars(result):
        y = getattr(result, field)
        assert y.device == x.device
        assert y.requires_grad
        np.testing.assert_allclose(
            y.detach().cpu().numpy(), [getattr(v, field) for v in ref], atol=tol, rtol=tol
        )
    t.testing.assert_close(mq.fourth_moment(x, kind=kind), result.fourth_moment, rtol=tol, atol=tol)
    (grad,) = t.autograd.grad(result.weight_fourth.sum(), x)
    assert grad.device == x.device and t.isfinite(grad).all()


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("mixed", [False, True])
def test_directional_derivative_cpp(rng, device, mixed):
    # Compare the physical tangent to an independent finite difference through C++.
    a, b = (random_amplitudes(3, rng) for _ in range(2))

    def path(theta):
        z = a + theta * b
        u = z / np.linalg.norm(z)
        if mixed:
            return 0.7 * np.outer(u, u.conj()) + 0.3 * np.eye(8) / 8
        return u

    def loss(theta):
        m = magicq.moments(path(theta))
        return m.witness2 if mixed else m.sre2

    eps = 1e-5
    direction = (path(eps) - path(-eps)) / (2 * eps)
    expected = (loss(eps) - loss(-eps)) / (2 * eps)
    dtype = t.complex64 if device == "mps" else t.complex128
    x = t.tensor(path(0), dtype=dtype, device=device, requires_grad=True)
    cost = mq.witness2 if mixed else mq.sre2
    (grad,) = t.autograd.grad(cost(x, rows=3), x)
    assert grad.device == x.device
    actual = np.vdot(grad.cpu().numpy(), direction).real
    assert actual == pytest.approx(expected, abs=2e-5 if device == "mps" else 2e-8)


@pytest.mark.parametrize("mixed", [False, True])
def test_gradcheck(mixed):
    x = t.randn((4, 2) if mixed else (4,), dtype=t.complex128, requires_grad=True)

    def fn(x):
        y = x / t.linalg.norm(x)
        if mixed:
            return mq.witness2(y @ y.mH, validate=False, rows=3)
        return mq.sre2(y, validate=False, rows=3)

    assert t.autograd.gradcheck(fn, x)
    assert t.autograd.gradgradcheck(fn, x)


def test_real_inputs_and_inference_cache():
    x = t.tensor([1.0, 0.0, 0.0, 0.0], requires_grad=True)
    with t.inference_mode():
        assert mq.sre2(x) == 0
    assert t.isfinite(t.autograd.grad(mq.sre2(x), x)[0]).all()
    with t.autocast("cpu", dtype=t.bfloat16):
        assert mq.sre2(x).dtype == t.float32
    assert mq.witness2(t.eye(4) / 4) == -4


@pytest.mark.parametrize("device", devices)
def test_invalid(device):
    for a in (
        [1.0, 1.0],
        [0.0, float("nan")],
        [0.0, 0.0, 1.0],
        [[1.0, 0.0], [1.0, 0.0]],
        [[1.0, 0.0], [0.0, 1.0]],
        [[1.1, 0.0], [0.0, -0.1]],
    ):
        with pytest.raises(ValueError):
            mq.moments(t.tensor(a, device=device))
    with pytest.raises(TypeError):
        mq.sre2(t.tensor([1, 0], device=device))
    with pytest.raises(ValueError):
        mq.sre2(t.eye(2, device=device))
    with pytest.raises(ValueError):
        mq.witness2(t.tensor([1.0, 0.0], device=device))
    with pytest.raises(ValueError):
        mq.moments(t.eye(2, device=device) / 2, rows=0)
    with pytest.raises(ValueError):
        mq.moments(t.eye(2, device=device), kind="invalid")


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("mixed", [False, True])
def test_parameterized_evolution_and_noise(device, mixed, rng):
    vec = random_amplitudes(3, rng)
    unitary = np.linalg.qr(rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)))[0].copy()

    def reference(theta, p):
        psi = magicq.State(vec)
        layer = magicq.Circuit(3).add(magicq.Gate([2, 0], unitary)).ry(1, theta)
        layer.apply(psi)
        layer.apply(psi)
        if mixed:
            rho = magicq.Density.pure(psi)
            rho.depolarize(0, p)
            return rho.elements(), magicq.moments(rho).witness2
        return psi.amplitudes(), magicq.moments(psi).sre2

    dtype = t.complex64 if device == "mps" else t.complex128
    x = t.tensor(vec, device=device, dtype=dtype)
    g = t.tensor(unitary, device=device, dtype=dtype)
    theta = x.real.new_tensor(0.74, requires_grad=True)
    p = x.real.new_tensor(0.23, requires_grad=True)
    c, s = (theta / 2).cos(), (theta / 2).sin()
    ry = t.stack([c, -s, s, c]).reshape(2, 2).to(dtype=dtype)
    initial = x[:, None] * x.conj()[None, :] if mixed else x
    out = mq.evolve(initial, [(g, [2, 0]), (ry, 1)], repetitions=2)
    if mixed:
        out = mq.depolarize(out, 0, p)
    val = mq.witness2(out) if mixed else mq.sre2(out)
    exact, ref = reference(0.74, 0.23)
    tol = 4e-5 if device == "mps" else 1e-9
    np.testing.assert_allclose(out.detach().cpu().numpy(), exact, atol=tol)
    assert float(val.detach()) == pytest.approx(ref, abs=tol)
    val.backward()
    eps = 1e-5
    grad = (reference(0.74 + eps, 0.23)[1] - reference(0.74 - eps, 0.23)[1]) / (2 * eps)
    assert float(theta.grad) == pytest.approx(grad, abs=tol)
    if mixed:
        noise_grad = (reference(0.74, 0.23 + eps)[1] - reference(0.74, 0.23 - eps)[1]) / (2 * eps)
        assert float(p.grad) == pytest.approx(noise_grad, abs=tol)


def test_gate_guardrails():
    v = t.tensor([1.0, 0.0, 0.0, 0.0])
    g = t.tensor([[0.0, 1.0], [1.0, 0.0]])
    t.testing.assert_close(mq.apply_gate(v, g, 0), t.tensor([0.0, 1.0, 0.0, 0.0]))
    for sites in ([], [1, 1], [3], [-1]):
        with pytest.raises(ValueError):
            mq.apply_gate(v, g, sites)
    with pytest.raises(ValueError):
        mq.apply_gate(v, g * 2, 1)
    with pytest.raises(TypeError):
        mq.apply_gate(v, g.double(), 1)
    with pytest.raises(ValueError):
        mq.depolarize(t.eye(4) / 4, 0, 1.1)


@pytest.mark.parametrize("device", devices)
def test_float32_histogram_accuracy(device, rng):
    z = t.tensor(random_amplitudes(10, rng), dtype=t.complex64, device=device)
    m = mq.moments(z)
    assert float(m.purity) == pytest.approx(1.0, abs=3e-6)
    t.testing.assert_close(m.fourth_moment, mq.fourth_moment(z), atol=1e-8, rtol=3e-6)


# PyTorch forward AD internally loads JIT decompositions on Python 3.14.
@pytest.mark.filterwarnings(
    "ignore:`torch.jit.script` is not supported in Python 3.14:FutureWarning"
)
@pytest.mark.parametrize("rows", [None, 2])
def test_cold_walsh_cache_under_func(rng, rows):
    x = t.tensor(random_density(2, rng), requires_grad=True)
    direction = t.tensor(random_density(2, rng)) - x.detach()

    def loss(rho):
        return mq.witness2(rho, validate=False, rows=rows)

    mq._walsh.cache_clear()
    try:
        # Repeat from fresh transform levels before making any eager call.
        first = t.func.jvp(t.func.grad(loss), (x,), (direction,))
        second = t.func.jvp(t.func.grad(loss), (x,), (direction,))
        grad = t.autograd.grad(loss(x), x, create_graph=True)[0]
        hvp = t.autograd.grad(grad, x, grad_outputs=direction)[0]
        t.testing.assert_close(first, (grad, hvp))
        t.testing.assert_close(second, first)
    finally:
        mq._walsh.cache_clear()
