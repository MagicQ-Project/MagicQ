"""Small MPS, MPO and DMRG paths against dense references."""

from __future__ import annotations

import numpy as np
import pytest
from pauli_oracle import ising_dense, oracle_moments, random_amplitudes

import magicq


def brickwork(n: int, layers: int) -> magicq.Circuit:
    c = magicq.Circuit(n)
    for layer in range(layers):
        for q in range(n):
            c.ry(q, 0.3 + 0.1 * q + 0.05 * layer).t(q)
        for q in range(layer % 2, n - 1, 2):
            c.cnot(q, q + 1)
    return c


def test_product_state_and_tensor_round_trip():
    mps = magicq.MPS.product("1101")
    assert mps.qubits() == 4
    psi = mps.state()
    expected = np.zeros(16, dtype=complex)
    expected[0b1011] = 1  # site 0 is the leftmost character and the least significant bit
    np.testing.assert_allclose(psi.amplitudes(), expected)
    tensors = mps.tensors()
    assert [t.shape for t in tensors] == [(1, 2, 1)] * 4
    rebuilt = magicq.MPS(tensors)
    np.testing.assert_allclose(rebuilt.state().amplitudes(), expected)


def test_mps_from_state_and_circuit_match_dense(rng):
    n = 6
    a = random_amplitudes(n, rng)
    mps = magicq.MPS.from_state(magicq.State(a))
    np.testing.assert_allclose(mps.state().amplitudes(), a, atol=1e-12)
    circuit = brickwork(n, 3)
    dense = magicq.State(a)
    circuit.apply(dense)
    info = mps.apply(circuit, magicq.Truncation(max_bond=0, cutoff=0.0))
    assert info.largest_bond >= 1
    np.testing.assert_allclose(mps.state().amplitudes(), dense.amplitudes(), atol=1e-10)
    assert mps.entanglement_entropy(3) == pytest.approx(
        dense_entropy(dense.amplitudes(), 3), abs=1e-10
    )
    reduced = mps.reduced([1, 2])
    expected = magicq.Density.pure(dense).reduced([1, 2])
    np.testing.assert_allclose(reduced.elements(), expected.elements(), atol=1e-12)


def dense_entropy(a: np.ndarray, prefix: int) -> float:
    n = int(np.log2(a.size))
    # Sites 0..prefix-1 are the low bits: reshape to (high, low).
    s = np.linalg.svd(a.reshape(2 ** (n - prefix), 2**prefix), compute_uv=False) ** 2
    s = s[s > 1e-15]
    return float(-(s * np.log2(s)).sum())


def test_pure_and_noisy_mpo_moments_match_dense(rng):
    n = 5
    psi = magicq.State.zero(n)
    brickwork(n, 2).apply(psi)
    mpo = magicq.MPO.pure(magicq.MPS.from_state(psi))
    rho = magicq.Density.pure(psi)
    exact = magicq.moments(rho)
    replica = mpo.replica_moments()
    assert replica.fourth_moment == pytest.approx(exact.fourth_moment, rel=1e-10)
    for site in (0, 2, 4):
        mpo.depolarize(site, 0.1)
        rho.depolarize(site, 0.1)
    np.testing.assert_allclose(mpo.reduced(list(range(n))).elements(), rho.elements(), atol=1e-12)
    noisy = mpo.replica_moments()
    assert noisy.purity == pytest.approx(magicq.moments(rho).purity, rel=1e-10)
    assert noisy.witness2 == pytest.approx(magicq.moments(rho).witness2, abs=1e-10)


def test_prefix_moments_and_block_witness(rng):
    n = 5
    psi = magicq.State.zero(n)
    brickwork(n, 2).apply(psi)
    mpo = magicq.MPO.pure(magicq.MPS.from_state(psi))
    mpo.dephase(1, 0.2)
    rho = magicq.Density.pure(psi)
    rho.dephase(1, 0.2)
    prefixes = mpo.prefix_moments(3)
    assert len(prefixes) == 3
    for k, result in enumerate(prefixes, start=1):
        block = rho.reduced(list(range(k)))
        expected = oracle_moments(block.elements())
        assert result.purity == pytest.approx(expected["purity"], rel=1e-10)
        assert result.witness2 == pytest.approx(expected["witness2"], abs=1e-9)
    sampled = mpo.sample_witness2(4000, 11, prefix=3)
    assert sampled.samples == 4000
    assert sampled.lower_95_bits <= prefixes[2].witness2 <= sampled.upper_95_bits


def test_sampled_sre2_interval_contains_exact():
    psi = magicq.State.zero(6)
    brickwork(6, 2).apply(psi)
    mps = magicq.MPS.from_state(psi)
    estimate = mps.sample_sre2(4000, 5)
    exact = magicq.moments(psi).sre2
    assert estimate.lower_95 <= exact <= estimate.upper_95
    words = mps.sample_paulis(3, 1)
    assert len(words) == 3 and all(len(s.word) == 6 for s in words)


def test_operator_mpo_matches_dense(rng):
    n = 4
    psi = magicq.State(random_amplitudes(n, rng))
    mps = magicq.MPS.from_state(psi)
    a = psi.amplitudes()
    h = magicq.xxz_hamiltonian(n, 0.6)
    assert magicq.OperatorMPO.xxz(n, 0.6).expectation(mps) == pytest.approx(
        a.conj() @ h @ a, abs=1e-12
    )
    ising = magicq.OperatorMPO.ising(n, 0.7)
    assert ising.expectation(mps) == pytest.approx(a.conj() @ ising_dense(n, 0.7) @ a, abs=1e-12)
    terms = [(-1.0, "XXII"), (-1.0, "IXXI"), (-1.0, "IIXX")] + [
        (-0.7, "I" * q + "Z" + "I" * (n - q - 1)) for q in range(n)
    ]
    from_terms = magicq.OperatorMPO.pauli_sum(terms)
    assert from_terms.expectation(mps) == pytest.approx(ising.expectation(mps), abs=1e-12)
    typed = magicq.OperatorMPO.pauli_sum([magicq.PauliTerm(c, w) for c, w in terms])
    assert typed.qubits() == n


def test_dmrg_ising_ground_state():
    n, field = 6, 0.8
    exact = np.linalg.eigvalsh(ising_dense(n, field))[0]
    options = magicq.DmrgOptions(sweeps=8, truncation=magicq.Truncation(max_bond=16, cutoff=1e-12))
    ground = magicq.dmrg(magicq.OperatorMPO.ising(n, field), magicq.MPS.product("0" * n), options)
    assert ground.sweep_energies[-1] == pytest.approx(exact, abs=1e-8)
    assert isinstance(ground.state, magicq.MPS)
    energy = magicq.OperatorMPO.ising(n, field).expectation(ground.state)
    assert energy.real == pytest.approx(exact, abs=1e-8)
    # The ground state is an ordinary MPS: blocks of it are dense reduced states.
    block = ground.state.reduced([0, 1, 2])
    expected = oracle_moments(block.elements())
    assert magicq.moments(block).witness2 == pytest.approx(expected["witness2"], abs=1e-10)


def test_dmrg_ground_state_replica_moments():
    n, field = 4, 1.0
    ground = magicq.dmrg(magicq.OperatorMPO.ising(n, field), magicq.MPS.product("0" * n))
    dense_sre2 = magicq.moments(ground.state.state()).sre2
    replica = magicq.MPO.pure(ground.state).replica_moments()
    assert replica.sre2 == pytest.approx(dense_sre2, abs=1e-9)


def test_dmrg_options_are_snapshotted():
    options = magicq.DmrgOptions()
    options.truncation.max_bond = 8
    assert options.truncation.max_bond == 8
    assert magicq.DmrgOptions().truncation.max_bond == 32
    ground = magicq.dmrg(magicq.OperatorMPO.ising(4, 1.0), magicq.MPS.product("0000"), options)
    options.sweeps = 0  # changing the options afterwards does not affect the finished run
    assert len(ground.sweep_energies) >= 1


def test_invalid_tensor_network_input():
    with pytest.raises(ValueError):
        magicq.MPS.product("01x")
    with pytest.raises(ValueError):
        magicq.MPS([np.zeros((1, 3, 1), dtype=complex)])
    mpo = magicq.MPO.pure(magicq.MPS.product("00"))
    with pytest.raises(ValueError):
        mpo.depolarize(5, 0.1)
    with pytest.raises(TypeError):
        magicq.MPO.product([None])


class GeneratedSequence:
    """A sequence that creates a new element on every access, as a lazy view does."""

    def __init__(self, make, length: int):
        self.make, self.length = make, length

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int):
        if not 0 <= index < self.length:
            raise IndexError(index)
        return self.make(index)


def mpo_values(mpo: magicq.MPO) -> np.ndarray:
    return np.concatenate([t.ravel() for t in mpo.tensors()])


SEQUENCE_ARGUMENTS = {
    "Density.mixture": (
        lambda states: magicq.Density.mixture([0.5, 0.5], states).elements().ravel(),
        lambda i: magicq.State.plus(6) if i == 0 else magicq.State.zero(6),
        2,
    ),
    "MPO.mixture": (
        lambda states: mpo_values(magicq.MPO.mixture([0.5, 0.5], states)),
        lambda i: magicq.MPS.product("010101" if i == 0 else "111000"),
        2,
    ),
    "MPO.product": (
        lambda sites: mpo_values(magicq.MPO.product(sites)),
        lambda i: magicq.Density.maximally_mixed(1),
        6,
    ),
}


@pytest.mark.parametrize("name", sorted(SEQUENCE_ARGUMENTS))
def test_sequence_arguments_may_create_their_elements(name):
    # Only the sequence creates and holds these elements; 0.1.0 read them after nanobind had
    # released its temporary copy of the sequence, and so after they were freed.
    call, make, length = SEQUENCE_ARGUMENTS[name]
    expected = call([make(i) for i in range(length)])
    for _ in range(20):
        np.testing.assert_allclose(call(GeneratedSequence(make, length)), expected)
