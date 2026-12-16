"""Verify exact-environment bond updates using complete finite-grid wave functions."""

import numpy as np
import pytest

import magicq as mq


def _dense(grid):
    return np.array(
        [grid.amplitude(format(i, f"0{grid.qubits()}b")[::-1]) for i in range(2 ** grid.qubits())]
    )


@pytest.mark.parametrize(("first", "second"), [(0, 1), (4, 1), (3, 4)])
def test_full_environment(first, second):
    random = np.random.default_rng(194)
    sites = []
    for i in range(6):
        r, c = divmod(i, 3)
        dims = (1 + r, 1 + int(c > 0), 2 - r, 1 + int(c < 2), 2)
        sites.append(random.normal(size=dims) + 1j * random.normal(size=dims))
    p = mq.PEPS(2, 3, sites)
    initial = _dense(p)
    dt, delta = 0.36, 0.81
    target = initial.copy()
    # XXZ conserves pair magnetization and only mixes the antiparallel states.
    for k in range(len(initial)):
        if ((k >> first) ^ (k >> second)) & 1:
            target[k] = np.exp(0.25j * dt * delta) * (
                np.cos(dt / 2) * initial[k]
                - 1j * np.sin(dt / 2) * initial[k ^ (1 << first) ^ (1 << second)]
            )
        else:
            target[k] *= np.exp(-0.25j * dt * delta)
    out = mq.full_update(p, first, second, dt, 2, delta, sweeps=18)
    actual = np.linalg.norm(_dense(out.state) - target) / np.linalg.norm(target)
    assert actual == pytest.approx(out.final_error, abs=1e-10)
    assert out.final_error < out.initial_error
    exact = mq.full_update(p, first, second, dt, 16, delta)
    np.testing.assert_allclose(_dense(exact.state), target, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(_dense(p), initial)


def test_full_update_repeated():
    p = mq.PEPS.product(3, 1, "010")
    r = mq.full_update(p, 0, 1, 0.15)
    assert r.converged
    back = mq.full_update(r.state, 1, 0, -0.15)
    np.testing.assert_allclose(_dense(back.state), _dense(p), atol=1e-11)
    with pytest.raises(ValueError):
        mq.full_update(p, 0, 2, 0.1)
    with pytest.raises(ValueError):
        mq.full_update(p, 0, 1, 0.1, 0)
    with pytest.raises((ValueError, RuntimeError)):
        mq.full_update(p, 0, 1, 0.1, max_elements=1)


@pytest.mark.parametrize(("first", "second"), [(0, 1), (1, 0), (0, 2), (2, 0)])
def test_periodic_full_update(first, second):
    random = np.random.default_rng(139)
    shape = (2,) * 5
    cell = mq.UnitCellIPEPS(
        2, 2, [random.normal(size=shape) + 1j * random.normal(size=shape) for _ in range(4)]
    )
    r = mq.full_update_cell(cell, first, second, 0.3, padding=2, sweeps=12)
    assert 0 < r.final_error < r.initial_error
    assert r.state.rows() == 2 and r.state.cols() == 2
    assert np.isfinite(r.state.observe(0, 0, chi=4, iterations=2).z)
    with pytest.raises(ValueError):
        mq.full_update_cell(cell, 0, 3, 0.3)


def test_periodic_dimer_update():
    # Opposite edges carry dimension one, so the repeated cell factors into dimers.
    a = np.zeros((1, 1, 1, 2, 2), complex)
    b = np.zeros((1, 2, 1, 1, 2), complex)
    a[0, 0, 0, 0, 0] = 1
    b[0, 0, 0, 0, 1] = 1
    cell = mq.UnitCellIPEPS(1, 2, [a, b])
    r = mq.full_update_cell(cell, 0, 1, 0.4, padding=1)
    assert r.final_error < 1e-10
    assert r.state.observe(0, 0, chi=8, iterations=2).z == pytest.approx(np.cos(0.4), abs=1e-10)


def test_cell_dimer_exact_gate():
    # Decoupled dimers have no external environment error, even after a gate.
    a = np.zeros((1, 1, 1, 2, 2), complex)
    b = np.zeros((1, 2, 1, 1, 2), complex)
    a[0, 0, 0, 0, 0] = b[0, 0, 0, 0, 1] = 1.0
    cell = mq.UnitCellIPEPS(1, 2, [a, b])
    for dt in (0.23, -0.04):
        cell = mq.full_update_cell(cell, 0, 1, dt).state
    for j in (0, 1):
        m = cell.observe(0, j, chi=4, iterations=5)
        assert m.converged
        assert m.z == pytest.approx((-1) ** j * np.cos(0.19), abs=1e-11)


def test_environment_budget():
    cell = mq.UnitCellIPEPS(1, 2, [np.ones((2,) * 5, complex)] * 2)
    with pytest.raises((ValueError, RuntimeError), match="network exceeds"):
        mq.full_update_cell(cell, 0, 1, 0.1, padding=2, max_elements=4096)
