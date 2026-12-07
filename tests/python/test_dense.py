"""Dense pure and mixed states against analytic values and the independent Pauli oracle."""

from __future__ import annotations

import math

import numpy as np
import pytest
from pauli_oracle import (
    X,
    Z,
    kron_chain,
    oracle_moments,
    pauli_expectations,
    random_amplitudes,
    random_density,
)

import magicq


def assert_moments(result: magicq.Moments, expected: dict, rel: float = 1e-11) -> None:
    for name in ("purity", "fourth_moment", "sre2", "witness2"):
        assert getattr(result, name) == pytest.approx(expected[name], rel=rel, abs=1e-12), name
    np.testing.assert_allclose(result.weight_fourth, expected["weight_fourth"], rtol=rel, atol=1e-13)


# ---- analytic noisy T state ---------------------------------------------------------------------
def test_pure_t_state_sre2_is_log2_four_thirds(noisy_t):
    psi, _ = noisy_t
    assert magicq.pauli_expectation(psi, 1, 0) == pytest.approx(1 / math.sqrt(2), abs=1e-15)
    m = magicq.moments(psi)
    assert m.purity == pytest.approx(1.0, abs=1e-15)
    assert m.fourth_moment == pytest.approx(0.75, abs=1e-15)
    assert m.sre2 == pytest.approx(math.log2(4 / 3), abs=1e-14)


def test_depolarized_t_state_closed_forms(noisy_t):
    _, rho = noisy_t
    r = 0.8 / math.sqrt(2)  # Bloch vector (r, r, 0) after (1 - p) shrinking with p = 0.2
    purity = (1 + 2 * r**2) / 2
    fourth = (1 + 2 * r**4) / 2
    w2 = 3 * math.log2(purity) - math.log2(fourth)
    m = magicq.moments(rho)
    assert m.purity == pytest.approx(0.82, abs=1e-14)
    assert m.fourth_moment == pytest.approx(fourth, abs=1e-14)
    assert m.witness2 == pytest.approx(w2, abs=1e-13)
    assert m.witness2 == pytest.approx(-0.127706, abs=5e-7)  # negative: decides nothing
    robustness = magicq.robustness(rho)
    assert robustness == pytest.approx(2 * r, abs=1e-12)  # |r_x| + |r_y| + |r_z|
    assert math.log2(robustness) == pytest.approx(0.178072, abs=5e-7)
    assert robustness > 1  # still magic
    (w,) = magicq.mixed_witnesses(rho, [2.0])
    assert w.order == 2.0
    assert w.witness == pytest.approx(m.witness2, abs=1e-12)


def test_witness_changes_sign_near_p_0_1566():
    def w2(p: float) -> float:
        psi = magicq.State.plus(1)
        magicq.Circuit(1).t(0).apply(psi)
        rho = magicq.Density.pure(psi)
        rho.depolarize(0, p)
        return magicq.moments(rho).witness2

    assert w2(0.155) > 0 > w2(0.158)


# ---- oracle comparisons -------------------------------------------------------------------------
@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_pure_moments_match_oracle(n, rng):
    a = random_amplitudes(n, rng)
    psi = magicq.State(a)
    expected = oracle_moments(np.outer(a, a.conj()))
    for threads in (1, 2, 0):
        assert_moments(magicq.moments(psi, threads), expected)
    assert magicq.fourth_moment(psi) == pytest.approx(expected["fourth_moment"], rel=1e-12)
    assert_moments(magicq.reference_moments(psi), expected)


@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_mixed_moments_match_oracle(n, rng):
    matrix = random_density(n, rng)
    rho = magicq.Density.from_matrix(matrix)
    expected = oracle_moments(matrix)
    assert_moments(magicq.moments(rho, 3), expected)
    assert magicq.fourth_moment(rho, 2) == pytest.approx(expected["fourth_moment"], rel=1e-12)
    assert_moments(magicq.reference_moments(rho), expected)
    pauli = magicq.PauliDensity.from_density(rho)
    w_dense = magicq.mixed_witnesses(rho, [0.5, 1.0, 2.0])
    w_pauli = magicq.mixed_witnesses(pauli, [0.5, 1.0, 2.0])
    for a, b in zip(w_dense, w_pauli):
        assert a.witness == pytest.approx(b.witness, abs=1e-12)


def test_pauli_expectation_and_coefficients_match_oracle(rng):
    n = 3
    matrix = random_density(n, rng)
    rho = magicq.Density.from_matrix(matrix)
    pauli = magicq.PauliDensity.from_density(rho)
    for (x, z), value in pauli_expectations(matrix).items():
        assert magicq.pauli_expectation(rho, x, z) == pytest.approx(value, abs=1e-13)
        assert pauli.coefficient(x, z) == pytest.approx(value, abs=1e-13)
    assert pauli.coefficients().shape == (4**n,)


def test_renyi_entropies_and_bell_magic(rng):
    psi = magicq.State(random_amplitudes(3, rng))
    m2 = magicq.moments(psi).sre2
    (s2,) = magicq.renyi_entropies(psi, [2.0])
    assert s2 == pytest.approx(m2, abs=1e-12)
    bell = magicq.bell_magic(psi)
    assert 0 <= bell.raw < 1
    assert bell.additive == pytest.approx(-math.log2(1 - bell.raw), rel=1e-12)


def test_qutrit_mana():
    a = 1 / math.sqrt(2)
    amplitudes = np.array([0, a, -a], dtype=complex)
    assert magicq.mana_qutrit_state(amplitudes) == pytest.approx(math.log2(5 / 3), abs=1e-12)
    assert magicq.mana_qutrit(np.outer(amplitudes, amplitudes.conj())) == pytest.approx(
        math.log2(5 / 3), abs=1e-12
    )


# ---- state operations ---------------------------------------------------------------------------
def test_circuit_matches_dense_matrices(rng):
    a = random_amplitudes(2, rng)
    psi = magicq.State(a)
    circuit = magicq.Circuit(2).h(0).cnot(0, 1).rz(1, 0.3).t(1)
    assert len(circuit) == 4
    circuit.apply(psi)
    h = np.array([[1, 1], [1, -1]]) / math.sqrt(2)
    cnot = np.eye(4)[[0, 3, 2, 1]]  # control qubit 0 (least significant), target qubit 1
    rz = np.diag([np.exp(-0.15j), np.exp(0.15j)])
    t = np.diag([1, np.exp(1j * math.pi / 4)])
    u = kron_chain(2, {1: t}) @ kron_chain(2, {1: rz}) @ cnot @ kron_chain(2, {0: h})
    np.testing.assert_allclose(psi.amplitudes(), u @ a, atol=1e-13)
    circuit.adjoint().apply(psi)
    np.testing.assert_allclose(psi.amplitudes(), a, atol=1e-13)


def test_gate_and_density_channels(rng):
    a = random_amplitudes(2, rng)
    rho = magicq.Density.pure(magicq.State(a))
    gate = magicq.Gate([1], X)
    rho.apply(gate)
    np.testing.assert_array_equal(gate.matrix(), X)
    assert gate.sites() == [1]
    expected = kron_chain(2, {1: X}) @ np.outer(a, a.conj()) @ kron_chain(2, {1: X})
    np.testing.assert_allclose(rho.elements(), expected, atol=1e-13)
    rho.depolarize(0, 0.3)
    traced = expected.reshape(2, 2, 2, 2)  # (q1, q0, q1', q0')
    reduced = np.einsum("aibi->ab", traced)
    expected = 0.7 * expected + 0.3 * np.kron(reduced, np.eye(2) / 2)
    np.testing.assert_allclose(rho.elements(), expected, atol=1e-13)
    assert rho.purity() == pytest.approx(np.trace(expected @ expected).real, abs=1e-13)
    rho.apply_kraus([0], [np.sqrt(0.5) * np.eye(2), np.sqrt(0.5) * Z])
    assert rho.reduced([1]).dimension() == 2


def test_exact_evolution_and_gibbs(rng):
    n = 3
    h = magicq.xxz_hamiltonian(n, 0.7)
    assert h.shape == (8, 8)
    np.testing.assert_allclose(h, h.conj().T)
    a = random_amplitudes(n, rng)
    w, v = np.linalg.eigh(h)
    expected = v @ (np.exp(-0.4j * w) * (v.conj().T @ a))
    out = magicq.evolve_exact(magicq.State(a), h, 0.4)
    np.testing.assert_allclose(out.amplitudes(), expected, atol=1e-12)
    g = magicq.gibbs(h, 1.3)
    boltzmann = v @ np.diag(np.exp(-1.3 * w)) @ v.conj().T
    np.testing.assert_allclose(g.elements(), boltzmann / np.trace(boltzmann), atol=1e-12)


def test_sampling_is_seeded():
    psi = magicq.State.plus(3)
    draws = psi.sample_basis(64, 7)
    assert draws.dtype == np.uint64 and draws.shape == (64,)
    np.testing.assert_array_equal(draws, psi.sample_basis(64, 7))
    rho = magicq.Density.maximally_mixed(2)
    assert rho.sample_basis(10, 1).max() < 4


def test_owned_objects_copy_their_input(rng):
    a = random_amplitudes(2, rng)
    psi = magicq.State(a)
    a[:] = 0  # changing the source must not change the state
    assert magicq.moments(psi).purity == pytest.approx(1.0)
    out = psi.amplitudes()
    out[:] = 0  # changing the returned copy must not change the state either
    assert np.linalg.norm(psi.amplitudes()) == pytest.approx(1.0)
    clone = psi.copy()
    magicq.Circuit(2).x(0).apply(clone)
    assert not np.allclose(clone.amplitudes(), psi.amplitudes())
    assert magicq.State([1, 0]).qubits() == 1  # plain sequences are accepted too


# ---- invalid input ------------------------------------------------------------------------------
def test_invalid_states_and_parameters():
    with pytest.raises(ValueError, match="normalized"):
        magicq.State(np.array([1, 1], dtype=complex))
    with pytest.raises(ValueError, match="power of two"):
        magicq.State(np.array([1, 0, 0], dtype=complex))
    with pytest.raises(ValueError, match="non-finite"):
        magicq.State(np.array([np.nan, 0], dtype=complex))
    with pytest.raises(ValueError, match="Hermitian"):
        magicq.Density.from_matrix(np.array([[0.5, 0.1j], [0.1j, 0.5]]))
    with pytest.raises(ValueError, match="positive"):
        magicq.Density.from_matrix(np.diag([1.5, -0.5]).astype(complex))
    with pytest.raises(ValueError):
        magicq.Density.from_matrix(np.eye(3) / 3)
    rho = magicq.Density.maximally_mixed(1)
    with pytest.raises(ValueError, match="probability"):
        rho.depolarize(0, 1.5)
    with pytest.raises(ValueError):
        rho.depolarize(3, 0.1)
    with pytest.raises(ValueError):
        magicq.robustness(magicq.Density.maximally_mixed(4))
    with pytest.raises(ValueError):
        magicq.Gate([0], np.eye(3))
    with pytest.raises(ValueError):
        magicq.Circuit(1).h(2).apply(magicq.State.zero(1))
    with pytest.raises(ValueError):
        rho.apply_kraus([0], [np.eye(2) * 2])  # not trace preserving
    with pytest.raises(TypeError):
        magicq.moments(magicq.State.zero(1), -1)
