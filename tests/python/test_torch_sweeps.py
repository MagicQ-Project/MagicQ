"""End-to-end gradients of sweep observables against independent references."""

import pytest

import magicq as mq

from magicq import torch_mps as tm
from magicq import torch_sweeps as tn

t = pytest.importorskip("torch")


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not t.cuda.is_available():
        pytest.skip("No CUDA or HIP device")
    return request.param


def scalar(x, device="cpu"):
    return t.tensor(x, dtype=t.float64, device=device, requires_grad=True)


def dense_xxz(n, d):
    from functools import reduce

    eye = t.eye(2, dtype=t.complex128, device=d.device)
    x = eye.flip(0)
    y = x * eye.new_tensor([[0, -1j], [1j, 0]])
    z = eye * eye.new_tensor([1, -1])
    ops = [(1, x), (1, y), (d, z)]
    return sum(
        c * reduce(t.kron, [eye] * j + [p, p] + [eye] * (n - j - 2)) / 4
        for j in range(n - 1)
        for c, p in ops
    )


def test_ground_to_quench(device):
    # Compare all the way from the pre-quench anisotropy to a local observable.
    a, b, dt = (scalar(v, device) for v in (0.73, 0.35, 0.07))
    g = tn.dmrg(tn.xxz(4, a), mq.MPS.product("0101"), sweeps=2, max_bond=4)
    r = tn.tdvp(tn.xxz(4, b), g.state, dt, 2, max_bond=4)
    w = tm.local_witness2(r.state, [1, 2])
    vals, vecs = t.linalg.eigh(dense_xxz(4, a))
    psi = t.linalg.matrix_exp(-2j * dt * dense_xxz(4, b)) @ vecs[:, 0]
    part = psi.reshape(2, 4, 2).permute(1, 0, 2).reshape(4, 4)
    from magicq.torch import witness2

    target = witness2(part @ part.mH)
    t.testing.assert_close(g.energy, vals[0], atol=2e-11, rtol=0)
    t.testing.assert_close(w, target, atol=2e-11, rtol=0)
    # The reference ground state has degenerate excited levels. Perturbing the
    # coupling in dense diagonalization avoids an ambiguous eigenbasis derivative.
    actual = t.autograd.grad(w, (a, b, dt))
    h = 1e-5

    def ref(delta):
        v = t.linalg.eigh(dense_xxz(4, delta))[1][:, 0]
        p = t.linalg.matrix_exp(-2j * dt * dense_xxz(4, b)) @ v
        x = p.reshape(2, 4, 2).permute(1, 0, 2).reshape(4, 4)
        return witness2(x @ x.mH)

    fd = (ref(a + h) - ref(a - h)) / (2 * h)
    expected = (fd, *t.autograd.grad(target, (b, dt)))
    for da, de in zip(actual, expected):
        assert abs(de) > 1e-6
        t.testing.assert_close(da, de, atol=2e-8, rtol=1e-6)


def test_multiplet_gradients():
    # The two leading Schmidt vectors can rotate freely. The projector is
    # smooth even at identical singular values, including for a tall matrix.
    basis, _ = tn._ops()
    d = t.tensor([1.0, 1.0, 0.4], dtype=t.complex128)
    x = t.cat([t.diag(d), t.zeros((1, 3), dtype=d.dtype)]).requires_grad_()

    def projector(v):
        u, _ = basis(v, 2, 0.0)
        return u @ u.mH

    assert t.autograd.gradcheck(projector, (x,), atol=2e-7, rtol=2e-5)
    with pytest.raises(ValueError, match="multiplet"):
        basis(x, 1, 0.0)
    near = t.diag(t.tensor([3.0, 1.0, 1.0 - 1e-11], dtype=t.complex128))
    reduced, loss = basis(near, 2, 0.0)
    assert reduced.shape == (3, 1) and loss.item() == pytest.approx(2 / 11)
    with pytest.raises(ArithmeticError, match="Degenerate"):
        tn.dmrg(tn.xxz(2, -1.0), mq.MPS.product("01"))


def test_truncated_complex_mpo():
    # Train both quadratures of a Hermitian end field. Check the response
    # after a full DMRG-to-TDVP trajectory with active truncation.
    def loss(z):
        w = list(tn.xxz(6, 0.81))
        field = t.stack((0 * z, z, z.conj(), 0 * z)).reshape(1, 2, 2, 1)
        w[0] = w[0] + field * z.new_tensor([0, 0, 0, 0, 1])
        g = tn.dmrg(w, mq.MPS.product("010101"), sweeps=2, max_bond=3)
        q = tn.tdvp(mq.OperatorMPO.ising(6, 0.4), g.state, 0.08, 2, max_bond=3)
        assert g.discarded_weight_sum > 1e-8 and q.discarded_weight_sum > 1e-8
        return tm.local_witness2(q.state, [1, 2])

    z = t.tensor(0.17 + 0.12j, dtype=t.complex128, requires_grad=True)
    (g,) = t.autograd.grad(loss(z), z)
    assert abs(g.real) > 1e-5 and abs(g.imag) > 1e-5
    with t.no_grad():
        for d in [1.0, 1j]:
            h = 1e-5
            fd = (loss(z + h * d) - loss(z - h * d)) / (2 * h)
            t.testing.assert_close((g * d).real if d == 1 else g.imag, fd, atol=3e-7, rtol=2e-6)


def test_checkpointed_complex_input():
    gen = t.Generator().manual_seed(183)
    sites = [
        t.randn(a, 2, b, dtype=t.complex128, generator=gen, requires_grad=True)
        for a, b in [(1, 2), (2, 3), (3, 2), (2, 1)]
    ]
    h = mq.OperatorMPO.pauli_sum([(0.51, "XYII"), (-0.3, "IIYZ"), (0.7, "IYXI")])

    def f(a, cp=False):
        state = tn.tdvp(h, [*sites[:1], a, *sites[2:]], 0.06, 1, max_bond=3, checkpoint=cp).state
        return tm.local_witness2(state, [0, 2])

    x = sites[1]
    (g,) = t.autograd.grad(f(x), x)
    (recomputed,) = t.autograd.grad(f(x, True), x)
    t.testing.assert_close(g, recomputed, atol=1e-11, rtol=1e-10)
    with t.no_grad():
        d = t.randn(x.shape, generator=gen, dtype=t.float64)
        for v in [d, 1j * d]:
            hstep = 1e-5
            fd = (f(x + hstep * v) - f(x - hstep * v)) / (2 * hstep)
            t.testing.assert_close((g.conj() * v).sum().real, fd, atol=2e-8, rtol=1e-6)


def test_matrix_free_adjoint(device):
    x = mq.MPS.product("010101")
    a = scalar(0.63, device)

    def loss(limit):
        gs = tn.dmrg(tn.xxz(6, a), x, max_bond=4, dense_limit=limit, sweeps=2)
        return gs.energy + tm.local_witness2(gs.state, [1, 3])

    v, u = loss(8), loss(256)
    t.testing.assert_close(v, u, atol=1e-9, rtol=0)
    t.testing.assert_close(t.autograd.grad(v, a), t.autograd.grad(u, a), atol=1e-7, rtol=1e-6)


def test_errors():
    x = mq.MPS.product("0101")
    h = tn.xxz(4)
    with pytest.raises(ValueError):
        tn.tdvp(h, x, t.tensor(float("nan")), 2)
    with pytest.raises(ValueError):
        tn.dmrg(h, x, sweeps=0)
    with pytest.raises(ValueError):
        tn.dmrg(h[:3], x)
    with pytest.raises(ValueError):
        tn.dmrg(h, [t.zeros(1, 2, 1)] * 4)
    with pytest.raises(ValueError):
        tn.dmrg(h, x, max_bond=0)
    with pytest.raises(ArithmeticError, match="polynomial"):
        tn.tdvp(h, x, 0.4, 1, order=4)
