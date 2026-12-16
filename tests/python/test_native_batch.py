"""Read-only CPU batches and terminal local noise from Pauli weight spectra."""

from __future__ import annotations

import numpy as np
import pytest
from pauli_oracle import pauli_expectations, random_amplitudes, random_density

from magicq import _core


@pytest.mark.parametrize("kind", ["state", "density"])
@pytest.mark.parametrize("count,threads", [(1, 3), (4, 0), (5, 2), (6, 1)])
def test_batch_against_pauli_enumeration(rng, kind, count, threads):
    # B=D is a batch of pure states when kind='state', even for a square array.
    draw = random_amplitudes if kind == "state" else random_density
    stack = np.stack([draw(2, rng) for _ in range(count)])
    stack.flags.writeable = False
    items = _core.batch_moments(stack, kind=kind, threads=threads)
    assert len(items) == count
    for a, item in zip(stack, items):
        rho = np.outer(a, a.conj()) if kind == "state" else a
        expected = np.zeros((2, 3))
        for (x, z), value in pauli_expectations(rho).items():
            expected[:, bin(x | z).count("1")] += np.array([value**2, value**4]) / 4
        np.testing.assert_allclose(
            [item.weight_second, item.weight_fourth], expected, rtol=1e-12, atol=1e-15
        )
        p, f = expected.sum(axis=1)
        assert item.purity == pytest.approx(p, abs=1e-13)
        assert item.fourth_moment == pytest.approx(f, abs=1e-13)
        assert item.sre2 == pytest.approx(np.log2(p / f), abs=1e-13)
        assert item.witness2 == pytest.approx(np.log2(p**3 / f), abs=1e-13)


def test_terminal_depolarization_matches_local_channels(rng):
    r = random_density(4, rng)
    m = _core.moments(r)
    for p in np.linspace(0, 1, 11):
        rho = _core.Density.from_matrix(r)
        for q in range(4):
            rho.depolarize(q, p)
        expected = _core.moments(rho)
        actual = _core.terminal_depolarization(m, p)
        for field in ("weight_second", "weight_fourth", "purity", "fourth_moment", "witness2"):
            np.testing.assert_allclose(getattr(actual, field), getattr(expected, field), atol=1e-13)
    for invalid in (-0.01, 1.01, float("nan")):
        with pytest.raises(ValueError, match="probability"):
            _core.terminal_depolarization(m, invalid)
    replica = _core.MPO.pure(_core.MPS.product("01")).replica_moments()
    with pytest.raises(ValueError, match="spectra"):
        _core.terminal_depolarization(replica, 0.3)


def test_batch_checks_every_row_and_recovers():
    data = np.eye(8, dtype=np.complex128)
    data[5] *= 2
    with pytest.raises(ValueError, match="batch entry 5.*normalized"):
        _core.batch_moments(data, threads=3)
    data[5] *= 0.5
    assert len(_core.batch_moments(data, threads=3)) == 8
    matrices = np.stack([np.eye(2) / 2, np.diag([1.25, -0.25])]).astype(complex)
    with pytest.raises(ValueError, match="batch entry 1.*positive"):
        _core.batch_moments(matrices, kind="density", threads=2)


def test_batch_shape_and_layout():
    good = np.eye(4, dtype=complex)
    assert _core.batch_moments(good[:0]) == []
    for x in (good.T, good.astype("complex64")):
        with pytest.raises(TypeError, match="complex128.*np.require"):
            _core.batch_moments(x)
    with pytest.raises(ValueError, match="kind"):
        _core.batch_moments(good, "mixed")
    with pytest.raises(ValueError, match="shape"):
        _core.batch_moments(good, "density")
    with pytest.raises(ValueError, match="shape"):
        _core.batch_moments(good[None], "state")
    with pytest.raises(ValueError, match="power of two"):
        _core.batch_moments(good[:, :3].copy())


@pytest.mark.parametrize("measure", [_core.moments, _core.fourth_moment])
def test_array_diagnostics(measure):
    with pytest.raises(ValueError, match="shape .*batch_moments"):
        measure(np.zeros((3, 4), dtype=complex))
    with pytest.raises(TypeError, match="complex64.*np.require"):
        measure(np.ones(2, dtype=np.complex64))
    with pytest.raises(TypeError, match="C-contiguous.*strides"):
        measure(np.ones(4, dtype=complex)[::2])
