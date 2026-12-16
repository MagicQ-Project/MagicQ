"""Hermitian double-layer boundary checks on complex, anisotropic PEPS."""

import numpy as np
import pytest

import magicq as mq


def _complex_grid(rows, cols):
    rng = np.random.default_rng(7501)
    sites = []
    for i in range(rows * cols):
        y, x = divmod(i, cols)
        shape = (
            3 if y else 1,
            2 if x else 1,
            3 if y + 1 < rows else 1,
            2 if x + 1 < cols else 1,
            2,
        )
        sites.append(rng.normal(size=shape) + 1j * rng.normal(size=shape))
    return mq.PEPS(rows, cols, sites)


@pytest.mark.parametrize(("rows", "cols"), [(2, 3), (3, 2), (3, 3)])
def test_boundary_pauli_complex(rows, cols):
    p = _complex_grid(rows, cols)
    for word in ("Y" * p.qubits(), "XZYIYXIZY"[: p.qubits()], "I" * (p.qubits() - 1) + "Y"):
        value = p.boundary_pauli(word, 128, 0.0)
        assert value.value == pytest.approx(p.pauli_expectation(word), abs=1e-11)
        assert value.discarded_weight_sum == pytest.approx(0, abs=1e-15)


def test_boundary_loss_accounting():
    p = _complex_grid(3, 3)
    norm = p.boundary_pauli("I" * 9, 2)
    last = p.boundary_pauli("I" * 8 + "Y", 2)
    assert norm.value == 1
    assert norm.largest_bond == last.largest_bond == 2
    assert norm.discarded_weight_sum > 0
    # No compression after the last row. Both sweeps share all truncated rows.
    assert last.discarded_weight_sum == pytest.approx(norm.discarded_weight_sum)
