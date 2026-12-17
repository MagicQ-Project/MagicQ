"""Check all-support Pauli powers against explicit strings and local channels."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from pauli_oracle import pauli_expectations, random_amplitudes, random_density

from magicq import _core


def _values(items):
    return np.array([(m.purity, m.fourth_moment, m.sre2, m.witness2) for m in items])


@pytest.mark.parametrize("kind", ["state", "density"])
@pytest.mark.parametrize("n", [0, 1, 2, 4])
def test_subsystem_pauli_oracle(rng, n, kind):
    if kind == "state":
        a = random_amplitudes(n, rng)
        state = _core.State(a)
        rho = np.outer(a, a.conj())
    else:
        a = rho = random_density(n, rng)
        state = _core.Density.from_matrix(a)
    a.flags.writeable = False
    strings = pauli_expectations(rho)
    expected = []
    for mask in range(1 << n):
        values = np.array([v for (x, z), v in strings.items() if ((x | z) & ~mask) == 0])
        scale = 2.0 ** -bin(mask).count("1")
        p = np.dot(values, values) * scale
        f = np.sum(values**4) * scale
        expected.append([p, f, np.log2(p / f), np.log2(p**3 / f)])
    for data, threads in [(state, 1), (state, 3), (a, 0), (a, 2)]:
        result = _core.subsystem_moments(data, threads=threads)
        assert len(result) == 1 << n
        assert result[-1].weight_second == result[-1].weight_fourth == []
        np.testing.assert_allclose(_values(result), expected, rtol=1e-12, atol=1e-13)
        table = _core.support_moments(data, threads=threads)
        assert table.qubits == n
        np.testing.assert_allclose(_values(table.moments()), expected, rtol=1e-12, atol=1e-13)
        selected = [table.region(mask=mask) for mask in range(1 << n)]
        np.testing.assert_allclose(_values(selected), expected, rtol=1e-12, atol=1e-13)
        assert selected[0].weight_second == selected[0].weight_fourth == []


def test_subsystem_terminal_channels_and_reuse(rng):
    # Unequal rates and non-contiguous masks catch missing pivots and bit reversals.
    a = random_density(5, rng, rank=32)
    rho = _core.Density.from_matrix(a)
    table = _core.support_moments(rho, threads=4)
    baseline = _values(table.moments())
    rho.dephase(3, 0.7)  # cached bins do not borrow from a mutable input
    profiles = [[0, 0.7, 0.05, 1, 0.2], [1] * 5, [0] * 5, rng.random(5).tolist()]
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(table.moments, profiles))
        selected = list(pool.map(lambda p: table.region(0b10101, probabilities=p), profiles))
    np.testing.assert_allclose(
        _values(selected), _values([r[0b10101] for r in results]), atol=1e-13
    )
    for probabilities, actual in zip(profiles, results):
        single = [table.region(mask, probabilities) for mask in range(32)]
        np.testing.assert_allclose(_values(single), _values(actual), rtol=1e-12, atol=1e-13)
        noisy = _core.Density.from_matrix(a)
        for site, p in enumerate(probabilities):
            noisy.depolarize(site, p)
        for mask, item in enumerate(actual[1:], start=1):
            keep = [q for q in range(5) if mask & (1 << q)]
            expected = _core.moments(noisy.reduced(keep))
            np.testing.assert_allclose(_values([item]), _values([expected]), rtol=1e-12, atol=1e-13)
    np.testing.assert_array_equal(_values(table.moments()), baseline)


def test_subsystem_limits_and_validation():
    state = _core.State.plus(3)
    for f in [_core.support_moments, _core.subsystem_moments]:
        with pytest.raises(ValueError, match="max_elements"):
            f(state, max_elements=7)
        with pytest.raises(TypeError, match="complex128"):
            f(np.ones(4, dtype=np.complex64))
        with pytest.raises(ValueError, match="positive"):
            f(np.diag([1.25, -0.25]).astype(complex))
    # A single support table fits the cap. Excess worker requests must be reduced.
    table = _core.support_moments(state, threads=12, max_elements=8)
    np.testing.assert_allclose(_values(table.moments()), [[1, 1, 0, 0]] * 8, atol=1e-13)
    with pytest.raises(ValueError, match="per qubit"):
        table.moments([0.25])
    with pytest.raises(ValueError, match="per qubit"):
        table.region(0, [0.25])
    with pytest.raises(ValueError, match="mask"):
        table.region(8)
    for mask in (-1, 1 << 80, 1.5):
        with pytest.raises((TypeError, OverflowError)):
            table.region(mask)
    for invalid in (-0.1, 1.1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="probability"):
            table.moments([0, invalid, 0])
        # Every supplied probability is checked, including sites outside the mask.
        with pytest.raises(ValueError, match="probability"):
            table.region(1, [0, invalid, 0])


@pytest.mark.parametrize("n", [0, 1, 4])
def test_batched_terminal_scan(n, rng):
    table = _core.support_moments(random_density(n, rng))
    profiles = [[0.0] * n, rng.random(n).tolist(), [1.0] * n]
    expected = np.stack([_values(table.moments(p)) for p in profiles])
    result = table.scan(profiles, max_rows=3 << n)
    assert result.dtype == np.float64
    assert result.flags.c_contiguous
    np.testing.assert_array_equal(result, expected)
    assert table.scan([]).shape == (0, 1 << n, 4)
    with pytest.raises(ValueError, match="max_rows"):
        table.scan(profiles, max_rows=(3 << n) - 1)
    with pytest.raises(ValueError):
        table.scan([[0] * (n + 1)])
    if n:
        for bad in (float("inf"), float("nan"), -0.01, 1.01):
            with pytest.raises(ValueError):
                table.scan([profiles[1], [bad] * n])
    with ThreadPoolExecutor(2) as pool:
        a, b = list(pool.map(table.scan, [profiles, profiles]))
    a[:] = 0
    del table
    np.testing.assert_array_equal(b, expected)
