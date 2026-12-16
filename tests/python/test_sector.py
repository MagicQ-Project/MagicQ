"""Independent exact diagonalization of the selected charge sector."""

import numpy as np
import pytest

import magicq as mq


def sector(bits, delta):
    n = len(bits)
    basis = [i for i in range(2**n) if bin(i).count("1") == bits.count("1")]
    h = np.zeros((len(basis), len(basis)))
    for k, i in enumerate(basis):
        for j in range(n - 1):
            if ((i >> j) ^ (i >> (j + 1))) & 1:
                h[k, k] -= delta / 4
                h[k, basis.index(i ^ (3 << j))] += 0.5
            else:
                h[k, k] += delta / 4
    return basis, np.linalg.eigh(h)


@pytest.mark.parametrize("bits", ["00", "01", "11111", "00101", "01010101", "00001111"])
def test_sector_dmrg(bits):
    basis, (e, _) = sector(bits, 0.83)
    r = mq.dmrg_u1(bits, 0.83, options=mq.DmrgOptions(sweeps=12))
    assert r.sweep_energies[-1] == pytest.approx(e[0], abs=1e-9)
    assert r.sweep_converged
    assert np.linalg.norm(r.state.state().amplitudes()[basis]) == pytest.approx(1.0)


@pytest.mark.parametrize("bits", ["10", "000", "00101", "01010101", "11110000"])
def test_sector_tdvp(bits):
    basis, (e, u) = sector(bits, 0.7)
    initial = basis.index(int(bits[::-1], 2))
    exact = u @ (np.exp(-0.1j * e) * u[initial, :])
    r = mq.tdvp_u1(
        bits, 0.0125, 8, 0.7, options=mq.TdvpOptions(truncation=mq.Truncation(64, 1e-22))
    )
    v = r.state.state().amplitudes()
    assert np.linalg.norm(v[basis]) == pytest.approx(1.0)
    assert np.linalg.norm(v[basis] - exact) < 1e-5
    assert r.energies[-1] == pytest.approx(r.energies[0], abs=1e-8)


def test_invalid_sector():
    with pytest.raises(ValueError):
        mq.dmrg_u1("210")
    with pytest.raises(ValueError):
        mq.tdvp_u1("001", 0.1, 0)


def test_sparse_grid():
    # One particle propagated along right/down paths with complex amplitudes.
    rng = np.random.default_rng(81)
    grid, down, right = [], [], []
    for i in range(9):
        shape = (1 + (i >= 3), 1 + (i % 3 > 0), 1 + (i < 6), 1 + (i % 3 < 2), 2)
        a = np.zeros(shape, complex)
        for u, left, d, r, s in np.ndindex(shape):
            if d + r + s - u - left == int(i == 0):
                a[u, left, d, r, s] = rng.normal() + 1j * rng.normal()
        grid.append(a)
        down.append(list(range(shape[2])))
        right.append(list(range(shape[3])))
    p = mq.PEPS(3, 3, grid)
    for word in ["IIIIIZIII", "ZZZZZZZZZ", "ZIZIZIZIZ"]:
        assert p.boundary_u1(word, down, right) == pytest.approx(p.pauli_expectation(word))
    with pytest.raises((RuntimeError, IndexError, ValueError)):
        p.boundary_u1("I" * 9, down, right, 1)
    right[0][1] = 7
    with pytest.raises(ValueError):
        p.boundary_u1("I" * 9, down, right)
