"""Fixtures for the MagicQ Python tests. Numerical helpers live in pauli_oracle.py."""

from __future__ import annotations

import numpy as np
import pytest


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(20271207)


@pytest.fixture
def noisy_t():
    """T|+> after depolarizing noise of probability 0.2, as a pure state and a Density."""
    import magicq

    psi = magicq.State.plus(1)
    magicq.Circuit(1).t(0).apply(psi)
    rho = magicq.Density.pure(psi)
    rho.depolarize(0, 0.2)
    return psi, rho
