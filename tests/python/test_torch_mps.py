"""Open-chain differentiable contractions against dense C++ evolution."""

from __future__ import annotations

import numpy as np
import pytest

import magicq
from magicq import torch_mps as mps

t = pytest.importorskip("torch")
devices = ["cpu"]
if t.backends.mps.is_available():
    devices.append("mps")
if t.cuda.is_available():
    devices.append("cuda")


def _chain(rng, bonds):
    def tensor(lft, rgt):
        shape = (lft, 2, rgt)
        return rng.normal(size=shape) + 1j * rng.normal(size=shape)

    return [tensor(a, b) for a, b in zip(bonds, bonds[1:])]


def _state(a):
    result = a[0]
    for v in a[1:]:
        result = np.tensordot(result, v, axes=(-1, 0))
    vec = result.T.reshape(-1)
    return magicq.State(vec / np.linalg.norm(vec))


def _to_torch(a, device):
    dtype = t.complex64 if device == "mps" else t.complex128
    return [t.tensor(v, dtype=dtype, device=device, requires_grad=True) for v in a]


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("sites", [[0], [1], [4], [0, 1], [2, 0], [0, 4], [4, 1], [2, 3]])
def test_noncanonical_reduction(device, sites, rng):
    a = _chain(rng, [1, 2, 3, 4, 2, 1])
    ref = magicq.Density.pure(_state(a)).reduced(sites)
    chain = _to_torch(a, device)
    actual = mps.reduced(chain, sites)
    tol = 3e-5 if device == "mps" else 1e-10
    assert actual.device == chain[0].device
    np.testing.assert_allclose(actual.detach().cpu().numpy(), ref.elements(), atol=tol)
    val = mps.local_witness2(chain, sites)
    assert float(val.detach()) == pytest.approx(magicq.moments(ref).witness2, abs=tol)
    grad = t.autograd.grad(val, chain)
    assert all(g.device == actual.device and t.isfinite(g).all() for g in grad)


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("sites", [[0], [1, 0], [2, 3], [3, 2], [3, 4], [4, 5]])
def test_gate_split_and_derivative(device, sites, rng):
    # These bonds exercise left, right and 4*middle representations.
    a = _chain(rng, [1, 2, 3, 1, 3, 2, 1])
    d = 1 << len(sites)
    keep = [sites[0], (sites[0] + 1) % 6]
    random_u = np.linalg.qr(rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)))[0].copy()

    def cpp(angle):
        state = _state(a)
        g = random_u * np.exp(1j * np.arange(d) * angle)
        state.apply(magicq.Gate(sites, g))
        rho = magicq.Density.pure(state).reduced(keep)
        return rho.elements(), magicq.moments(rho).witness2

    chain = _to_torch(a, device)
    u = t.tensor(random_u, device=device, dtype=chain[0].dtype)
    theta = u.real.new_tensor(0.63, requires_grad=True)
    phase = theta * t.arange(d, device=device, dtype=theta.dtype)
    gate = u * t.complex(phase.cos(), phase.sin())
    out = mps.apply_gate(chain, gate, sites)
    block = mps.reduced(out, keep)
    value = mps.local_witness2(out, keep)
    (grad,) = t.autograd.grad(value, theta)
    ref, expected = cpp(0.63)
    tol = 5e-5 if device == "mps" else 1e-8
    np.testing.assert_allclose(block.detach().cpu().numpy(), ref, atol=tol)
    assert float(value.detach()) == pytest.approx(expected, abs=tol)
    eps = 1e-5
    slope = (cpp(0.63 + eps)[1] - cpp(0.63 - eps)[1]) / (2 * eps)
    assert float(grad) == pytest.approx(slope, abs=tol)


def test_mps_gradcheck(rng):
    xs = _to_torch(_chain(rng, [1, 2, 2, 1]), "cpu")
    assert t.autograd.gradcheck(lambda *a: mps.local_witness2(a, [2, 0]), xs)


@pytest.mark.parametrize("device", devices)
def test_very_long_chain(device):
    plus = t.tensor([1.0, 1.0], device=device).reshape(1, 2, 1) * 1e10
    expected = t.full((4, 4), 0.25, device=device)
    t.testing.assert_close(mps.reduced([plus] * 128, [4, 80]), expected)


def test_checks():
    v = t.ones((1, 2, 1))
    for sites in ([], [0, 0], [0, 1, 2], [-1], [5]):
        with pytest.raises(ValueError):
            mps.reduced([v] * 3, sites)
    for tensors in ([], [v * 0], [v * float("nan")], [t.ones((1, 2, 3))], [t.ones((2, 2, 1))]):
        with pytest.raises(ValueError):
            mps.reduced(tensors, 0)
    with pytest.raises(ValueError):
        mps.apply_gate([v] * 3, t.eye(4), [0, 2])
    with pytest.raises(ValueError, match="exceeding"):
        mps.apply_gate([v] * 3, t.eye(4), [0, 1], max_bond=1)
    with pytest.raises(ValueError, match="unitary"):
        mps.apply_gate([v] * 3, 2 * t.eye(4), [0, 1])


@pytest.mark.parametrize("device", devices)
def test_degenerate_bell_spectrum(device):
    # Local unitaries preserve the exact Schmidt degeneracy of a Bell pair.
    dtype = t.complex64 if device == "mps" else t.complex128
    zero = t.tensor([1.0, 0.0], device=device, dtype=dtype).reshape(1, 2, 1)
    plus = t.ones_like(zero) / 2**0.5
    cx = t.eye(4, device=device, dtype=dtype)[[0, 3, 2, 1]]
    theta = zero.real.new_tensor(0.46, requires_grad=True)
    c, s = (theta / 2).cos(), (theta / 2).sin()
    ry = t.stack([c, -s, s, c]).reshape(2, 2).to(dtype)
    pair = mps.apply_gate([plus, zero], cx, [0, 1])
    pair = mps.apply_gate(pair, ry, 0)
    t.testing.assert_close(mps.reduced(pair, 0), t.eye(2, dtype=dtype, device=device) / 2)
    val = mps.local_witness2(pair, [0, 1])
    (grad,) = t.autograd.grad(val, theta)

    def cpp(angle):
        state = magicq.State.zero(2)
        magicq.Circuit(2).h(0).cnot(0, 1).ry(0, angle).apply(state)
        return magicq.moments(state).sre2

    expected = (cpp(0.46001) - cpp(0.45999)) / 2e-5
    assert abs(expected) > 0.1
    assert float(grad) == pytest.approx(expected, abs=3e-5 if device == "mps" else 1e-8)


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("sites,segment", [([4], True), ([0, 8], 3), ([6, 2], 2)])
def test_segmented_replay(device, sites, segment, rng):
    chain = _to_torch(_chain(rng, [1, 2, 3, 2, 4, 5, 4, 3, 2, 1]), device)
    eager = mps.local_witness2(chain, sites)
    replay = mps.local_witness2(chain, sites, checkpoint=segment)
    t.testing.assert_close(eager, replay)
    t.testing.assert_close(t.autograd.grad(eager, chain), t.autograd.grad(replay, chain))
    with t.no_grad():
        t.testing.assert_close(
            mps.reduced(chain, sites, checkpoint=segment), mps.reduced(chain, sites)
        )


def test_segmented_saved_storage(rng):
    # Count unique activation storage held at the end of forward, excluding
    # references to the input chain. This is independent of allocator caching.
    chain = _to_torch(_chain(rng, [1] + [8] * 31 + [1]), "cpu")
    inputs = {site.untyped_storage().data_ptr() for site in chain}

    def saved(segment):
        held = {}

        def record(x):
            storage = x.untyped_storage()
            if storage.data_ptr() not in inputs:
                held[storage.data_ptr()] = storage.nbytes()
            return x.detach()

        with t.autograd.graph.saved_tensors_hooks(record, lambda x: x):
            value = mps.local_witness2(chain, [8, 23], checkpoint=segment)
        assert value.requires_grad
        return sum(held.values())

    assert saved(True) < saved(False) // 2


@pytest.mark.parametrize("invalid", [0, -1, 1.5, None])
def test_invalid_segment(invalid):
    with pytest.raises(ValueError, match="checkpoint"):
        mps.reduced([t.ones(1, 2, 1)], 0, checkpoint=invalid)


def test_replay_through_gate_with_frozen_sites(rng):
    inputs = _to_torch(_chain(rng, [1, 2, 3, 3, 4, 2, 2, 1]), "cpu")
    frozen = [site.detach() for site in inputs]
    theta = t.tensor(0.46, dtype=t.float64, requires_grad=True)

    def loss(angle):
        c, s = (angle / 2).cos(), (angle / 2).sin()
        gate = t.stack([c, -s, s, c]).reshape(2, 2).to(frozen[0].dtype)
        chain = mps.apply_gate(frozen, gate, 1)
        return mps.local_witness2(chain, [6, 1], checkpoint=2)

    assert t.autograd.gradcheck(loss, (theta,))
    assert abs(float(t.autograd.grad(loss(theta), theta)[0])) > 1e-8


# PyTorch forward AD internally loads JIT decompositions on Python 3.14.
@pytest.mark.filterwarnings(
    "ignore:`torch.jit.script` is not supported in Python 3.14:FutureWarning"
)
@pytest.mark.parametrize("left", [True, False])
@pytest.mark.parametrize("dtype", [t.float64, t.complex128])
def test_single_adjoint(left, dtype):
    # Vary all entries independently, even anti-Hermitian perturbations.
    d = 2 if left else 3
    env = t.randn(d, d, dtype=dtype, requires_grad=True)
    v = t.randn(2, 2, 3, dtype=dtype, requires_grad=True)

    def apply(e, a):
        return mps._single_op()(e, a, left)

    assert t.autograd.gradcheck(apply, (env, v), check_forward_ad=True, fast_mode=True)
    assert t.autograd.gradgradcheck(apply, (env, v), fast_mode=True)
    t.testing.assert_close(t.vmap(apply)(env[None], v[None])[0], apply(env, v))


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("checkpoint", [False, 2])
def test_single_adjoint_chain(device, checkpoint, monkeypatch, rng):
    # Force the large-bond path on small tensors, including a pair separated
    # by two sites where off-diagonal environments cannot be symmetrized.
    chain = _to_torch(_chain(rng, [1, 2, 3, 2, 4, 3, 2, 3, 1]), device)
    sites = [5, 2]
    reference = mps.local_witness2(chain, sites)
    expected = t.autograd.grad(reference, chain)
    monkeypatch.setattr(mps, "_use_single", lambda env, v: True)
    result = mps.local_witness2(chain, sites, checkpoint=checkpoint)
    t.testing.assert_close(result, reference)
    t.testing.assert_close(t.autograd.grad(result, chain), expected)
