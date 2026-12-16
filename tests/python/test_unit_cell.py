"""Independent double-layer contraction for unequal complex cell tensors."""

import numpy as np
import pytest

import magicq as mq


def test_unit_cell_product():
    v = np.array([1, 1j]).reshape((1, 1, 1, 1, 2))
    w = np.array([1, 0], dtype=complex).reshape(v.shape)
    p = mq.UnitCellIPEPS(2, 2, [v, w, w, v])
    a = p.observe(0, 0)
    assert a.converged
    np.testing.assert_allclose([a.x, a.y, a.z], [0, 1, 0], atol=1e-12)
    assert p.observe(0, 1).z == pytest.approx(1)
    with pytest.raises(ValueError):
        p.observe(2, 0)
    with pytest.raises(ValueError):
        p.observe(1, 0, chi=0)


def patch(tensors, op):
    # Sum both external virtual indices against the identity at every edge.
    terms = []
    for i in range(3):
        for j in range(3):
            a = tensors[((i - 1) % 2) * 2 + (j - 1) % 2]
            local = op if i == j == 1 else np.eye(2)
            t = np.einsum("uldrs,ULDRt,st->uUlLdDrR", a.conj(), a, local)
            labels = [i * 3 + j, 12 + i * 4 + j, (i + 1) * 3 + j, 12 + i * 4 + j + 1]
            terms.extend([t.reshape(tuple(d * d for d in a.shape[:4])), labels])
            for axis, edge in enumerate((i == 0, j == 0, i == 2, j == 2)):
                if edge:
                    terms.extend([np.eye(a.shape[axis]).ravel(), [labels[axis]]])
    return np.einsum(*terms, [], optimize=True)


def test_unit_cell_random():
    rng = np.random.default_rng(4399)
    sites = []
    for i in range(2):
        for _j in range(2):
            shape = (1 + i, 2, 2 - i, 2, 2)
            sites.append(rng.normal(size=shape) + 1j * rng.normal(size=shape))
    a = mq.UnitCellIPEPS(2, 2, sites).observe(0, 0, chi=16, iterations=1)
    denom = patch(sites, np.eye(2))
    for actual, op in zip(
        [a.x, a.y, a.z], [[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]]
    ):
        np.testing.assert_allclose(actual, patch(sites, op) / denom, atol=1e-11)
    assert not a.converged
    with pytest.raises(ValueError):
        mq.UnitCellIPEPS(1, 1, sites[:1])


def test_unit_cell_ising():
    # Split the positive interaction weight with a real symmetric square root.
    k, h = 0.12, 0.18
    f = np.array([[np.sqrt(np.cosh(k / 2)), s * np.sqrt(np.sinh(k / 2))] for s in (1, -1)])
    t = np.einsum("su,sl,sd,sr,s->uldrs", f, f, f, f, np.exp(np.array([h, -h]) / 2))
    a = mq.UnitCellIPEPS(1, 1, [t]).observe(0, 0, chi=8, iterations=12, tolerance=1e-8)
    b = mq.IPEPS.ising(k, h).ctmrg(chi=8, tolerance=1e-10)
    np.testing.assert_allclose([a.x, a.y, a.z], [b.x, 0, b.z], atol=1e-7)
