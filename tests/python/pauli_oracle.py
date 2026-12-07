"""Shared helpers: random states and an independent NumPy Pauli oracle.

The oracle builds every Pauli string as a dense Kronecker product and never calls MagicQ, so
it checks the native kernels from first principles. Qubit 0 is the least significant bit of a
basis index, so the string acting on qubits (n-1, ..., 0) is P_{n-1} (x) ... (x) P_0.
"""

from __future__ import annotations

import itertools
from functools import reduce

import numpy as np

I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)
LETTERS = {"I": I2, "X": X, "Y": Y, "Z": Z}


def pauli_from_masks(n: int, x: int, z: int) -> np.ndarray:
    """Hermitian Pauli string with X on bits of x, Z on bits of z and Y where both are set."""
    factors = []
    for q in reversed(range(n)):
        xb, zb = (x >> q) & 1, (z >> q) & 1
        factors.append(Y if xb and zb else X if xb else Z if zb else I2)
    return reduce(np.kron, factors, np.eye(1, dtype=complex))


def pauli_expectations(rho: np.ndarray) -> dict[tuple[int, int], float]:
    n = int(np.log2(rho.shape[0]))
    out = {}
    for x, z in itertools.product(range(2**n), repeat=2):
        # tr(rho P) = sum_ij rho_ij P_ji as one scalar contraction, without a matrix product.
        out[(x, z)] = float(np.real(np.einsum("ij,ji->", rho, pauli_from_masks(n, x, z))))
    return out


def oracle_moments(rho: np.ndarray) -> dict[str, object]:
    """Purity, fourth moment, SRE2, W2 and the weight spectrum from all 4^n expectations."""
    n = int(np.log2(rho.shape[0]))
    d = 2**n
    second = 0.0
    weights = np.zeros(n + 1)
    for (x, z), value in pauli_expectations(rho).items():
        second += value**2
        weights[bin(x | z).count("1")] += value**4
    purity = second / d
    weights /= d
    fourth = weights.sum()
    sre2 = np.log2(purity) - np.log2(fourth)
    return {
        "purity": purity,
        "fourth_moment": fourth,
        "sre2": sre2,
        "witness2": sre2 + 2 * np.log2(purity),
        "weight_fourth": weights,
    }


def random_amplitudes(n: int, rng: np.random.Generator) -> np.ndarray:
    v = rng.normal(size=2**n) + 1j * rng.normal(size=2**n)
    return v / np.linalg.norm(v)


def random_density(n: int, rng: np.random.Generator, rank: int = 3) -> np.ndarray:
    a = rng.normal(size=(2**n, rank)) + 1j * rng.normal(size=(2**n, rank))
    rho = a @ a.conj().T
    return rho / np.trace(rho).real


def kron_chain(n: int, site_ops: dict[int, np.ndarray]) -> np.ndarray:
    """Operator with the given single-site factors (qubit 0 least significant)."""
    return reduce(np.kron, [site_ops.get(q, I2) for q in reversed(range(n))],
                  np.eye(1, dtype=complex))


def ising_dense(n: int, field: float, exchange: float = 1.0) -> np.ndarray:
    """Open chain H = -exchange sum X_i X_{i+1} - field sum Z_i."""
    h = np.zeros((2**n, 2**n), dtype=complex)
    for i in range(n - 1):
        h -= exchange * kron_chain(n, {i: X, i + 1: X})
    for i in range(n):
        h -= field * kron_chain(n, {i: Z})
    return h
