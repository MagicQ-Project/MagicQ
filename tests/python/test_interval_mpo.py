"""Cross-check contiguous MPO sweeps against independent dense calculations."""

from __future__ import annotations

import numpy as np
import pytest
from pauli_oracle import oracle_moments, random_amplitudes, random_density

import magicq as mq


def test_all_intervals_with_a_complex_bond_gauge(rng):
    rho = mq.Density.from_matrix(random_density(4, rng, rank=6))
    sites = mq.MPO.from_density(rho).tensors()
    for i, site in enumerate(sites[:-1]):
        gauge = np.exp(2j * np.pi * rng.random(site.shape[2]))
        site *= gauge
        sites[i + 1] /= gauge[:, None, None]

    chain = mq.MPO(sites)
    moments = chain.interval_moments()
    projections = chain.interval_projection()
    assert len(moments) == len(projections) == 10
    row = 0
    for left in range(4):
        for right in range(left + 1, 5):
            block = rho.reduced(list(range(left, right))).elements()
            expected = oracle_moments(block)
            for name in ("purity", "fourth_moment", "sre2", "witness2"):
                assert getattr(moments[row], name) == pytest.approx(expected[name], abs=1e-10)
            u, v, z = block[0, 0].real, block[-1, -1].real, block[0, -1]
            margin = 2 * (abs(z.real) + abs(z.imag) - min(u, v))
            assert projections[row] == pytest.approx((u + v, margin), abs=1e-12)
            row += 1
    for j, result in enumerate(chain.prefix_moments()):
        assert moments[j].witness2 == pytest.approx(result.witness2, abs=1e-12)


def test_chunked_intervals():
    chain = mq.MPO.mixture([0.25, 0.75], [mq.MPS.product(s) for s in ("01101", "10100")])
    chain.amplitude_damp(1, 0.23)
    chain.depolarize(3, 0.38)
    for method in (chain.interval_moments, chain.interval_projection):
        rows = method(max_length=3)
        chunks = method(max_length=3, stop=2) + method(max_length=3, start=2)
        assert len(rows) == len(chunks) == 12
        for i, block in enumerate(rows):
            if isinstance(block, mq.Moments):
                assert chunks[i].witness2 == pytest.approx(block.witness2, abs=1e-12)
            else:
                assert chunks[i] == pytest.approx(block, abs=1e-12)
        assert method(start=2, stop=2) == []


@pytest.mark.parametrize("interleaved", [False, True])
def test_projection_of_purity_matched_cnot(interleaved):
    a = 0.84
    q = a**3 * np.sqrt((2 + a**2) / 3)
    pre, post = (a, a) if interleaved else (1, np.sqrt(q))
    psi = mq.State.zero(2)
    mq.Circuit(2).h(0).t(0).apply(psi)
    rho = mq.Density.pure(psi)
    for site in (0, 1):
        rho.depolarize(site, 1 - pre)
    mq.Circuit(2).cnot(0, 1).apply(rho)
    for site in (0, 1):
        rho.depolarize(site, 1 - post)
    mpo = mq.MPO.from_density(rho)
    both = mpo.interval_moments()[1]
    success, margin = mpo.interval_projection()[1]
    assert both.purity == pytest.approx((1 + 3 * q**2) / 4, abs=1e-12)
    assert both.witness2 < 0
    assert success == pytest.approx((1 + (a**3 if interleaved else q)) / 2, abs=1e-12)
    assert (margin > 0) == (not interleaved)
    assert mq.robustness(rho) == pytest.approx(1 + max(0, margin), abs=1e-10)


def test_small_and_zero_probability_projections():
    chain = mq.MPO.product([mq.Density.maximally_mixed(1)] * 128)
    success, margin = chain.interval_projection(stop=1)[-1]
    assert success == pytest.approx(2.0**-127, rel=1e-12, abs=0)
    assert margin == pytest.approx(-success, rel=1e-12, abs=0)
    assert chain.interval_moments(stop=1)[-1].witness2 == pytest.approx(-256, abs=1e-10)
    disjoint = mq.MPO.pure(mq.MPS.product("01"))
    assert disjoint.interval_projection()[1] == (0, 0)


def test_interval_bounds_and_budgets(rng):
    mpo = mq.MPO.from_density(mq.Density.from_matrix(random_density(3, rng)))
    for method in (mpo.interval_moments, mpo.interval_projection):
        with pytest.raises(ValueError, match="max_length"):
            method(max_length=4)
        with pytest.raises(ValueError, match="endpoint"):
            method(start=2, stop=1)
        with pytest.raises(ValueError, match="endpoint"):
            method(stop=4)
        with pytest.raises(ValueError, match="budget"):
            method(max_elements=0)
        with pytest.raises(ValueError, match="output"):
            method(max_elements=5)
    with pytest.raises(ValueError, match="workspace"):
        mpo.interval_moments(max_elements=15)
    assert len(mpo.interval_projection(max_elements=6)) == 6


def test_product_cuts_chunking_and_long_replica_path():
    # Nonuniform bonds exercise both factorization across unit bonds and a
    # connected interval long enough that four-copy propagation wins.
    for depth in (1, 2):
        psi = mq.MPS.product("0" * 10)
        circuit = mq.Circuit(10)
        for layer in range(depth):
            for i in range(10):
                circuit.ry(i, 0.13 * i + 0.45).rz(i, i - 1.2)
            for i in range(layer, 9, 2):
                circuit.cnot(i, i + 1)
        psi.apply(circuit)
        chain = mq.MPO.pure(psi)
        for i in range(10):
            chain.depolarize(i, 0.07)
        rows = chain.interval_moments()
        chunks = chain.interval_moments(stop=3) + chain.interval_moments(start=3)
        assert len(rows) == len(chunks) == 55
        for i, row in enumerate(rows):
            assert row.witness2 == pytest.approx(chunks[i].witness2, abs=1e-10)
        for i, prefix in enumerate(chain.prefix_moments()):
            assert rows[i].witness2 == pytest.approx(prefix.witness2, abs=1e-10)
        interior = chain.reduced(list(range(1, 9)))
        assert rows[17].witness2 == pytest.approx(mq.moments(interior).witness2, abs=1e-10)


def test_adaptive_label_and_replica_sweeps_agree(rng):
    # Mixture of complex product states with nonunitary virtual basis changes.
    # For length 6, label storage peaks at 4**5 * 5, whereas a four-copy
    # environment needs 5**4. Force the two paths on exactly the same input.
    sites, rank = 7, 5
    vectors = rng.normal(size=(rank, sites, 2)) + 1j * rng.normal(size=(rank, sites, 2))
    vectors /= np.linalg.norm(vectors, axis=2, keepdims=True)
    weights = np.arange(1.0, rank + 1)
    weights /= weights.sum()
    states = [mq.MPS([q.reshape(1, 2, 1) for q in sample]) for sample in vectors]
    tensors = mq.MPO.mixture(weights.tolist(), states).tensors()
    for i in range(sites - 1):
        gauge = rng.normal(size=(rank, rank)) + 1j * rng.normal(size=(rank, rank))
        gauge = np.linalg.qr(gauge)[0] @ np.diag(np.geomspace(0.7, 1.8, rank))
        tensors[i] = tensors[i] @ gauge
        tensors[i + 1] = np.einsum("ab,bcd->acd", np.linalg.inv(gauge), tensors[i + 1])
    chain = mq.MPO([np.ascontiguousarray(t) for t in tensors])
    labels = chain.interval_moments(max_length=6, max_elements=4**5 * rank)
    replicas = chain.interval_moments(max_length=6, max_elements=rank**4)
    with pytest.raises(ValueError, match="workspace"):
        chain.interval_moments(max_length=6, max_elements=rank**4 - 1)
    expected_rows = sum(min(sites - i, 6) for i in range(sites))
    assert len(labels) == len(replicas) == expected_rows
    row = 0
    for i in range(sites):
        psi = np.ones((rank, 1), dtype=complex)
        for j in range(i, min(i + 6, sites)):
            psi = (vectors[:, j, :, None] * psi[:, None, :]).reshape(rank, -1)
            dense = (psi.T * weights) @ psi.conj()
            expected = mq.moments(np.ascontiguousarray(dense))
            for name in ("purity", "fourth_moment", "sre2", "witness2"):
                for result in (labels[row], replicas[row]):
                    assert getattr(result, name) == pytest.approx(getattr(expected, name), abs=1e-10)
            row += 1


@pytest.mark.parametrize("phase", [np.pi / 4, -3 * np.pi / 4, np.pi / 2])
def test_uniform_string_coherence_and_traced_exterior(phase):
    # An interior GHZ block has a complex off-diagonal matrix unit. Losing
    # any one of its spins kills that term exactly. The outer qubits are mixed.
    n = 8
    psi = mq.MPS.product("0" * n)
    gates = mq.Circuit(n).h(1).rz(1, phase)
    for i in range(1, n - 2):
        gates.cnot(i, i + 1)
    psi.apply(gates)
    rho = mq.MPO.pure(psi)
    for q in (0, n - 1):
        rho.depolarize(q, 1)
    rho.dephase(4, 0.15)
    row = rho.interval_projection(start=1, stop=2)
    assert len(row) == n - 1
    for success, margin in row[: n - 3]:
        assert success == pytest.approx(1, abs=1e-12)
        assert margin == pytest.approx(-1, abs=1e-12)
    success, margin = row[n - 3]
    assert success == pytest.approx(1, abs=1e-12)
    assert margin == pytest.approx(0.85 * (abs(np.cos(phase)) + abs(np.sin(phase))) - 1, abs=1e-12)
    # Mixed spectator has no off-diagonal term, so the decoded margin changes.
    assert row[-1] == pytest.approx((0.5, -0.5), abs=1e-12)


def test_single_site_at_minimum_budget(noisy_t):
    _, rho = noisy_t
    chain = mq.MPO.product([rho])
    assert chain.interval_projection(max_elements=1)[0] == pytest.approx(
        (1, 0.8 * np.sqrt(2) - 1), abs=1e-12
    )
    single = chain.interval_moments(max_elements=1)
    assert len(single) == 1
    assert single[0].witness2 == pytest.approx(mq.moments(rho).witness2, abs=1e-12)


def test_wide_nonuniform_bonds_with_exact_label_cap(rng):
    # Across the eight-site MPO the internal bonds are 4,16,64,256,64,16,4.
    # A D^4 workspace would require over four billion coefficients, but the
    # label path fits in 65,536. A tiny cap must be rejected before allocation.
    state = mq.State(random_amplitudes(8, rng))
    rho = mq.Density.pure(state)
    chain = mq.MPO.pure(mq.MPS.from_state(state))
    assert max(t.shape[-1] for t in chain.tensors()) == 256
    for site in (0, 3, 5, 6):
        rho.depolarize(site, 0.09)
        chain.depolarize(site, 0.09)
    rows = chain.interval_moments(max_elements=4**8)
    proj = chain.interval_projection(max_elements=256)
    assert len(rows) == len(proj) == 36
    with pytest.raises(ValueError, match="workspace"):
        chain.interval_moments(max_elements=4**8 - 1)
    with pytest.raises(ValueError, match="boundary"):
        chain.interval_projection(max_elements=255)
    row = 0
    for i in range(8):
        for j in range(i + 1, 9):
            reduced = rho.reduced(list(range(i, j)))
            dense = mq.moments(reduced)
            assert rows[row].witness2 == pytest.approx(dense.witness2, abs=1e-10)
            assert rows[row].purity == pytest.approx(dense.purity, abs=1e-10)
            assert rows[row].fourth_moment == pytest.approx(dense.fourth_moment, abs=1e-10)
            m = reduced.elements()
            u, v, z = m[0, 0].real, m[-1, -1].real, m[0, -1]
            expected = 2 * (abs(z.real) + abs(z.imag) - min(u, v))
            assert proj[row] == pytest.approx((u + v, expected), abs=1e-10)
            row += 1
