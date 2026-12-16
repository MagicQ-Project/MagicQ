"""Independent dense evolution and classical transfer-matrix checks."""

import numpy as np
import pytest

import magicq as mq


@pytest.mark.parametrize("bits", ["00", "11", "01", "00101", "01010101", "10110001"])
def test_charge(bits):
    cap = mq.Truncation(128, 1e-24)
    run = mq.tebd_u1(bits, 0.15, 5, 0.73, -0.9, cap)
    full = mq.tebd_xxz(mq.MPS.product(bits), 0.15, 5, 0.73, -0.9, cap)
    v = run.state.state().amplitudes()
    np.testing.assert_allclose(v, full.state.state().amplitudes(), atol=5e-11)
    assert max(abs(z) for i, z in enumerate(v) if bin(i).count("1") != bits.count("1")) < 1e-11


def test_truncated_charge():
    run = mq.tebd_u1("01" * 5, 0.2, 14, truncation=mq.Truncation(4, 1e-14))
    assert run.largest_bond == 4 and run.discarded_weight_sum > 0
    v = run.state.state().amplitudes()
    assert sum(abs(z) ** 2 for i, z in enumerate(v) if bin(i).count("1") == 5) == pytest.approx(1)
    with pytest.raises(ValueError):
        mq.tebd_u1("012", 0.1, 4)


@pytest.mark.parametrize("rows,cols", [(1, 3), (3, 1), (2, 2), (2, 3)])
def test_grid_gate(rows, cols):
    bits = "011010"[: rows * cols]
    psi = mq.PEPS.product(rows, cols, bits)
    v = psi.state().amplitudes()
    dt = 0.16
    for c in [0, 1, 2, 3, 2, 1, 0]:
        t = dt if c == 3 else dt / 2
        for i in range(len(bits)):
            r, col = divmod(i, cols)
            if (col if c < 2 else r) % 2 != c % 2:
                continue
            if col + 1 == cols if c < 2 else r + 1 == rows:
                continue
            j = i + (1 if c < 2 else cols)
            old = v.copy()
            for k in range(len(v)):
                if ((k >> i) ^ (k >> j)) & 1:
                    v[k] = np.exp(0.2j * t) * (
                        np.cos(t / 2) * old[k] - 1j * np.sin(t / 2) * old[k ^ (1 << i) ^ (1 << j)]
                    )
                else:
                    v[k] *= np.exp(-0.2j * t)
    out = mq.tebd_2d(psi, dt, 1, 32, 0.8, 1e-24)
    np.testing.assert_allclose(out.state.state().amplitudes(), v, atol=1e-10)
    assert psi.amplitude(bits) == 1


def test_ising_environment():
    # Dominant row-transfer eigenvector of an independent periodic strip.
    n, coupling, field = 8, 0.15, 0.13
    spins = 1.0 - 2 * ((np.arange(2**n)[:, None] >> np.arange(n)) & 1)
    a = (coupling * (spins * np.roll(spins, 1, axis=1)) + field * spins).sum(axis=1)
    transfer = np.exp((a[:, None] + a[None, :]) / 2 + coupling * (spins @ spins.T))
    p = np.linalg.eigh(transfer)[1][:, -1] ** 2
    result = mq.IPEPS.ising(coupling, field).ctmrg(16)
    assert result.converged
    assert result.z == pytest.approx(p @ spins[:, 0], abs=2e-6)
    assert not mq.IPEPS.ising(0.43, 0.005).ctmrg(8, 2).converged


def test_ipeps_product():
    t = np.array([3.0, 4.0]).reshape((1, 1, 1, 1, 2))
    r = mq.IPEPS(t).ctmrg()
    assert r.x == pytest.approx(24 / 25)
    assert r.z == pytest.approx(-7 / 25)
    with pytest.raises(ValueError):
        mq.IPEPS(np.arange(32.0).reshape((2, 2, 2, 2, 2)))
    with pytest.raises(ValueError):
        mq.tebd_2d(mq.PEPS.product(2, 2, "0110"), 0.1, 1, 0)
