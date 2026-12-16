"""Independent dense checks of heterogeneous cells and complex two-site gates."""

import numpy as np
import pytest

import magicq as mq


def _complex(rng, shape):
    return rng.normal(size=shape) + 1j * rng.normal(size=shape)


def _density(cell, site, expected):
    rho = cell.ctmrg_density(*divmod(site, cell.cols()), chi=8, tolerance=1e-10)
    assert rho.converged and rho.residual <= 1e-10
    assert rho.dimension == len(expected)
    assert rho.min_eigenvalue == pytest.approx(np.linalg.eigvalsh(expected)[0], abs=1e-10)
    np.testing.assert_allclose(rho.data, expected, atol=1e-10, rtol=0)


@pytest.mark.parametrize("vertical", [False, True])
@pytest.mark.parametrize("bond", [2, 3])
def test_wrapped_gate(vertical, bond):
    # Independent dimers span the periodic seam. The optimal fit is the truncated
    # Schmidt decomposition of the exact gate output, with qutrit index first.
    rng = np.random.default_rng(802)
    a = _complex(rng, (1, 1, 1, bond, 3))
    b = _complex(rng, (1, bond, 1, 1, 4))
    initial = a.reshape(bond, 3).T @ b.reshape(bond, 4)
    initial /= np.linalg.norm(initial)
    if vertical:
        a, b = (t.transpose(1, 0, 3, 2, 4).copy() for t in (a, b))
    cell = mq.UnitCellIPEPS(2 if vertical else 1, 1 if vertical else 2, [b, a])
    gate = np.ascontiguousarray(np.linalg.qr(_complex(rng, (12, 12)))[0])
    target = (gate @ initial.ravel()).reshape(3, 4)
    u, s, vh = np.linalg.svd(target, full_matrices=False)
    optimal = (u[:, :bond] * s[:bond]) @ vh[:bond]
    optimal /= np.linalg.norm(optimal)
    out = mq.full_update_gate(cell, 1, 0, gate, chi=8)
    assert out.environment_converged
    assert out.final_error == pytest.approx(np.linalg.norm(s[bond:]), abs=1e-10)
    tb, ta = out.state.tensors()
    assert (ta.shape, tb.shape) == (a.shape, b.shape)
    actual = ta.reshape(bond, 3).T @ tb.reshape(bond, 4)
    assert abs(np.vdot(actual, optimal)) / np.linalg.norm(actual) == pytest.approx(1, abs=1e-11)
    _density(out.state, 1, optimal @ optimal.conj().T)
    _density(out.state, 0, optimal.T @ optimal.conj())
    _density(cell, 1, initial @ initial.conj().T)


def test_heterogeneous_weighted_fit():
    # A repeated four-site plaquette. The lower row supplies a nontrivial
    # environment for the upper pair. Compare the fit in the physical basis.
    def ket(tensors):
        a, b, c, d = tensors
        return np.einsum("ijp,jkq,ilr,kls->pqrs", a[0, 0], b[0, :, :, 0], c[:, 0, 0], d[:, :, 0, 0])

    rng = np.random.default_rng(23)
    shapes = [(1, 1, 2, 2, 3), (1, 2, 2, 1, 2), (2, 1, 1, 2, 4), (2, 2, 1, 1, 3)]
    tensors = [_complex(rng, shape) for shape in shapes]
    cell = mq.UnitCellIPEPS(2, 2, tensors)
    gate = np.ascontiguousarray(np.linalg.qr(_complex(rng, (6, 6)))[0])
    target = gate @ ket(tensors).reshape(6, -1)
    out = mq.full_update_gate(cell, 0, 1, gate, chi=8, sweeps=20)
    assert out.environment_converged
    assert 0 < out.final_error < out.initial_error
    actual = ket(out.state.tensors()).reshape(6, -1)
    diff = actual * (np.vdot(actual, target) / np.vdot(actual, actual)) - target
    assert out.final_error == pytest.approx(np.linalg.norm(diff) / np.linalg.norm(target), abs=1e-9)


def test_qudit_guards():
    t = np.ones((1, 1, 1, 1, 3), complex)
    cell = mq.UnitCellIPEPS(1, 2, [t, t])
    with pytest.raises(ValueError):
        cell.ctmrg(0, 0)
    with pytest.raises(ValueError):
        cell.observe(0, 0)
    with pytest.raises(ValueError):
        mq.full_update_infinite(cell, 0, 1, 0.1)
    with pytest.raises(ValueError):
        mq.full_update_cell(cell, 0, 1, 0.1)
    for gate in (
        np.eye(4, dtype=complex),
        np.ones((3, 27), complex),
        np.full((9, 9), np.nan, complex),
    ):
        with pytest.raises(ValueError):
            mq.full_update_gate(cell, 0, 1, gate)
    with pytest.raises(ValueError):
        cell.ctmrg_density(0, 2)
