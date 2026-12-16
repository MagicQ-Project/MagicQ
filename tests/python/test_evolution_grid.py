"""Independent time evolution and finite tensor-network oracles."""

import numpy as np
import pytest

import magicq as mq


@pytest.mark.parametrize("n", [2, 4, 6])
def test_real_time(n):
    psi = mq.MPS.product("01" * (n // 2))
    v = psi.state().amplitudes()
    h = mq.OperatorMPO.xxz(n, 0.8)
    e, u = np.linalg.eigh(mq.xxz_hamiltonian(n, 0.8))
    target = u @ (np.exp(-0.2j * e) * (u.conj().T @ v))
    for solve in (lambda dt, k: mq.tebd_xxz(psi, dt, k, 0.8), lambda dt, k: mq.tdvp(h, psi, dt, k)):
        runs = [solve(0.1, 2), solve(0.025, 8)]
        errors = [np.linalg.norm(r.state.state().amplitudes() - target) for r in runs]
        assert errors[1] < 2e-5 and errors[1] <= errors[0] + 1e-12
        assert runs[1].times == pytest.approx(np.arange(9) * 0.025)
        assert len(runs[1].energies) == 9
        assert abs(runs[1].energies[-1] - h.expectation(runs[1].state)) < 1e-10
        np.testing.assert_allclose(psi.state().amplitudes(), v)


def test_complex_tdvp():
    psi = mq.MPS.product("01")
    h = mq.OperatorMPO.pauli_sum([(1.0, "YI")])
    out = mq.tdvp(h, psi, 0.15, 2)
    np.testing.assert_allclose(
        out.state.state().amplitudes(), [0, 0, np.cos(0.3), np.sin(0.3)], atol=1e-12
    )
    with pytest.raises(ValueError):
        mq.tdvp(h, psi, np.nan, 2)
    with pytest.raises(ValueError):
        mq.tebd_xxz(psi, 0.2, 0)


def grid(rows, cols):
    rng = np.random.default_rng(1216)
    sites = []
    for i in range(rows * cols):
        r, c = divmod(i, cols)
        shape = (1 + (r > 0), 1 + (c > 0), 1 + (r + 1 < rows), 1 + (c + 1 < cols), 2)
        sites.append(rng.normal(size=shape) + 1j * rng.normal(size=shape))
    return mq.PEPS(rows, cols, sites)


@pytest.mark.parametrize(("rows", "cols"), [(1, 1), (1, 4), (2, 3), (3, 2), (3, 3)])
def test_grid(rows, cols):
    p = grid(rows, cols)
    n = rows * cols
    args = []
    for k, a in enumerate(p.tensors()):
        r, c = divmod(k, cols)
        left = 20 + (cols + 1) * r + c
        args.extend([a, [k, left, k + cols, left + 1, 40 + k]])
    v = np.einsum(*args, list(range(40, 40 + n))[::-1], optimize=True).flatten()
    assert p.norm_squared() == pytest.approx(np.vdot(v, v).real, rel=1e-11)
    v /= np.linalg.norm(v)
    np.testing.assert_allclose(p.state().amplitudes(), v, atol=1e-12)
    keep = [n - 1, 0] if n > 1 else [0]
    dense = mq.Density.pure(mq.State(v)).reduced(keep)
    np.testing.assert_allclose(p.reduced(keep).elements(), dense.elements(), atol=1e-12)
    word = ("XYZ" * n)[:n]
    matrices = {"X": [[0, 1], [1, 0]], "Y": [[0, -1j], [1j, 0]], "Z": [[1, 0], [0, -1]]}
    op = np.ones((1, 1))
    for name in word[::-1]:
        op = np.kron(op, matrices[name])
    exact = np.vdot(v, op @ v)
    assert p.pauli_expectation(word) == pytest.approx(exact, abs=1e-11)
    assert p.boundary_pauli(word, 32, 0.0).value == pytest.approx(exact, abs=1e-11)


def test_grid_limits():
    p = grid(3, 6)
    assert p.workspace() == 256
    assert p.boundary_pauli("Z" + "I" * 17, 2).largest_bond <= 2
    with pytest.raises((ValueError, RuntimeError)):
        p.norm_squared(255)
    with pytest.raises(ValueError):
        p.state()
    with pytest.raises(ValueError):
        p.reduced([0, 0])
    assert mq.PEPS.product(4, 4, "0" * 16).boundary_pauli("X" * 16, 4).value == 0


@pytest.mark.parametrize(("rows", "cols"), [(2, 4), (4, 2), (3, 3)])
def test_shared_boundary(rows, cols):
    p = grid(rows, cols)
    n = rows * cols
    for word in ("I" * n, "I" * (n - 1) + "Y", "I" * (n - 2) + "XZ"):
        measured = p.boundary_pauli(word, 32, 0.0)
        assert measured.value == pytest.approx(p.pauli_expectation(word), abs=1e-11)


def test_reduced_away_from_center():
    rng = np.random.default_rng(4812)
    v = rng.normal(size=256) + 1j * rng.normal(size=256)
    state = mq.MPS.from_state(mq.State(v / np.linalg.norm(v)))
    for _ in range(2):
        dense = mq.Density.pure(state.state())
        for keep in ([6], [3, 1], [7, 4], [6, 2, 4], [2, 3, 4], [1, 0]):
            np.testing.assert_allclose(
                state.reduced(keep).elements(), dense.reduced(keep).elements(), atol=1e-11
            )
        state.apply(mq.xxz_step(8, 0.1), mq.Truncation(64, 1e-14))
