"""Infinite-environment checks independent of the PEPS contraction routines."""

import numpy as np
import pytest

import magicq as mq


def _ladder():
    # A periodic array of infinite two-leg ladders. No finite ends on either rail.
    rng = np.random.default_rng(4217)
    sites = []
    for j in range(4):
        shape = (1 + j // 2, 2, 2 - j // 2, 2, 2)
        sites.append(rng.normal(size=shape) + 1j * rng.normal(size=shape))
    return sites


def _block(sites):
    # Fuse two columns. The cell is cut immediately before column 1, so the
    # rail bond across the cell boundary is internal. Physical order 1,3,0,2.
    def column(j):
        return np.einsum("lbrs,bxzt->lxrzst", sites[j][0], sites[2 + j][:, :, 0]).reshape(
            4, 4, 2, 2
        )

    return np.einsum("abij,bckm->acijkm", column(1), column(0))


def _inner(block):
    # Left and right Perron eigenvectors give the exact infinite norm metric.
    flat = block.reshape(4, 4, 16)
    transfer = np.einsum("abs,cds->acbd", flat.conj(), flat).reshape(16, 16)

    def fixed(t):
        vals, vecs = np.linalg.eig(t)
        return vecs[:, np.argmax(abs(vals))].reshape(4, 4)

    left, right = fixed(transfer.T), fixed(transfer)

    def inner(a, b):
        return np.einsum(
            "ac,abs,cds,bd->", left, a.reshape(4, 4, -1).conj(), b.reshape(4, 4, -1), right
        )

    norm = inner(block, block)
    return lambda a, b: inner(a, b) / norm


def _apply(state, op, axes):
    moved = np.moveaxis(state, axes, range(len(axes)))
    result = (op @ moved.reshape(op.shape[1], -1)).reshape(moved.shape)
    return np.moveaxis(result, range(len(axes)), axes)


@pytest.mark.parametrize("transpose", [False, True])
def test_ladder_ctmrg(transpose):
    sites = _ladder()
    block = _block(sites)
    inner = _inner(block)
    if transpose:
        sites = [sites[j].transpose(1, 0, 3, 2, 4).copy() for j in (0, 2, 1, 3)]
    cell = mq.UnitCellIPEPS(2, 2, sites)
    ops = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
    for axis, j in enumerate((1, 3, 0, 2), 2):
        row, col = divmod(j, 2)
        if transpose:
            row, col = col, row
        m = cell.ctmrg(row, col, chi=8, iterations=64, tolerance=1e-10)
        assert m.converged
        expected = [inner(block, _apply(block, op, (axis,))) for op in ops]
        np.testing.assert_allclose([m.x, m.y, m.z], expected, atol=1e-8, rtol=0)


@pytest.mark.parametrize(("second", "axis"), [(0, 4), (3, 3)])
def test_ladder_update(second, axis):
    sites = _ladder()
    block = _block(sites)
    inner = _inner(block)
    dt, delta = 0.37, 0.81
    h = np.diag([delta, -delta, -delta, delta]) / 4
    h[1, 2] = h[2, 1] = 0.5
    vals, vecs = np.linalg.eigh(h)
    gate = (vecs * np.exp(-1j * dt * vals)) @ vecs.T
    target = _apply(block, gate, (2, axis))
    cell = mq.UnitCellIPEPS(2, 2, sites)
    out = mq.full_update_infinite(cell, 1, second, dt, chi=8, ctm_tolerance=1e-10, delta=delta)
    assert out.environment_converged
    assert 0 < out.final_error < out.initial_error
    # UnitCellIPEPS normalizes tensors. Recover the least-squares overall
    # scalar to evaluate the error in the original frozen exterior.
    approx = _block(out.state.tensors())
    diff = approx * (inner(approx, target) / inner(approx, approx)) - target
    error = np.sqrt(inner(diff, diff).real)
    assert out.final_error == pytest.approx(error, abs=2e-8)


def test_phase_grid():
    # An infinite weighted graph state. Each edge gives a controlled phase.
    # When tracing all but one site, phases outside its star cancel exactly.
    angles = np.array([0.27, -0.49, 0.37, 0.61, -0.15, 0.44])
    prob = np.array([0.2, 0.65, 0.55, 0.4, 0.3, 0.7])
    sites = []
    for j, theta in enumerate(angles):
        f = np.array([[1, 1], [1, np.exp(1j * theta)]])
        spin = [np.sqrt(1 - prob[j]), 1j * np.sqrt(prob[j])]
        sites.append(np.einsum("su,sl,sd,sr,s->uldrs", np.eye(2), np.eye(2), f, f, spin))
    cell = mq.UnitCellIPEPS(2, 3, sites)
    for j in (0, 5):
        row, col = divmod(j, 3)
        left = row * 3 + (col - 1) % 3
        right = row * 3 + (col + 1) % 3
        other = (j + 3) % 6
        xy = 2j * np.sqrt(prob[j] * (1 - prob[j]))
        for neighbor, owner in ((other, other), (other, j), (left, left), (right, j)):
            xy *= 1 + prob[neighbor] * np.expm1(1j * angles[owner])
        m = cell.ctmrg(row, col, chi=8)
        assert m.converged
        np.testing.assert_allclose([m.x + 1j * m.y, m.z], [xy, 1 - 2 * prob[j]], atol=1e-8)


def test_periodic_field():
    # Squaring the amplitude removes local phases and gives an Ising model
    # with alternating fields. Contract whole spin rows independently.
    fields = np.array([[0.17, -0.21], [0.05, 0.11]])
    kx, ky = 0.084, 0.11

    def row_magnetization(width):
        spins = 1 - 2 * ((np.arange(2**width)[:, None] >> np.arange(width)) & 1)
        weights = np.exp(
            kx * (spins * np.roll(spins, 1, axis=1)).sum(axis=1)
            + np.tile(fields, (1, width // 2)) @ spins.T
        )
        transfer = np.exp(ky * (spins @ spins.T))
        step = np.sqrt(weights[0])[:, None] * transfer * np.sqrt(weights[1])[None, :]
        v = np.ones(len(spins))
        for _ in range(16):
            v = step @ (step.T @ v)
            v /= np.linalg.norm(v)
        return (v**2) @ spins[:, :2]

    expected = row_magnetization(8)
    np.testing.assert_allclose(expected, row_magnetization(10), atol=2e-8, rtol=0)

    def factors(k):
        return np.array([[np.sqrt(np.cosh(k / 2)), s * np.sqrt(np.sinh(k / 2))] for s in (1, -1)])

    v, h = factors(ky), factors(kx)
    sites = []
    for j, field in enumerate(fields.flat):
        weight = np.exp([field / 2, -field / 2 + 0.17j * j])
        sites.append(np.einsum("su,sl,sd,sr,s->uldrs", v, h, v, h, weight))
    cell = mq.UnitCellIPEPS(2, 2, sites)
    for j, z in enumerate(expected):
        m = cell.ctmrg(0, j, chi=8, iterations=40, tolerance=1e-10)
        assert m.converged
        assert m.z == pytest.approx(z, abs=2e-7)


def test_ctm_controls_and_shared_environment():
    cell = mq.UnitCellIPEPS(2, 2, _ladder())
    all_sites = cell.ctmrg_all(chi=8, iterations=1)
    assert len(all_sites) == 4
    for j, m in enumerate(all_sites):
        assert not m.converged
        assert m.hermiticity_error < 1e-12
        assert m.z == pytest.approx(cell.ctmrg(*divmod(j, 2), chi=8, iterations=1).z)
    for kwargs in (dict(chi=0), dict(iterations=0), dict(tolerance=np.nan), dict(chi=10**6)):
        with pytest.raises(ValueError):
            cell.ctmrg(0, 0, **kwargs)
    with pytest.raises(ValueError):
        cell.ctmrg(2, 0)
    for j in (0, 3, 9):
        with pytest.raises(ValueError):
            mq.full_update_infinite(cell, 0, j, 0.1)
    update = mq.full_update_infinite(cell, 0, 1, 0.0, iterations=1)
    assert not update.environment_converged
    assert update.final_error < 1e-12
    assert update.state.tensors()[0].shape == cell.tensors()[0].shape


def test_degenerate_bond_retention():
    # At a vanishing time step the effective rank is smaller than the stored bond.
    a = np.zeros((1, 1, 1, 3, 2), complex)
    b = np.zeros((1, 3, 1, 1, 2), complex)
    a[0, 0, 0, 0, 0] = b[0, 0, 0, 0, 1] = 1.0
    cell = mq.UnitCellIPEPS(1, 2, [a, b])
    for dt in (0.0, 0.25, -0.25):
        result = mq.full_update_infinite(cell, 0, 1, dt, chi=4)
        assert result.environment_converged and result.converged
        assert result.final_error < 1e-10
        cell = result.state
        assert cell.tensors()[0].shape == a.shape
        assert cell.tensors()[1].shape == b.shape
    assert cell.ctmrg(0, 0, chi=4).z == pytest.approx(1.0)


def test_unequal_virtual_bonds():
    # Repeated 2 by 3 clusters with unequal internal dimensions and a wrapped edge.
    rng = np.random.default_rng(19)
    sites = []
    for i in range(6):
        shape = (1 + i // 3, 1 + (i + 2) % 3, 2 - i // 3, 1 + i % 3, 2)
        sites.append(rng.normal(size=shape) + 1j * rng.normal(size=shape))
    cell = mq.UnitCellIPEPS(2, 3, sites)
    for i, m in enumerate(cell.ctmrg_all(16, 24, 1e-10)):
        patch = cell.observe(i // 3, i % 3, 16, 6, 1e-11)
        assert m.converged
        np.testing.assert_allclose([m.x, m.y, m.z], [patch.x, patch.y, patch.z], atol=1e-10, rtol=0)
