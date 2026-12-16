"""GPU and CPU cross-checks for sparse physical-leg transfer."""

import numpy as np
import pytest

import magicq as mq
from magicq import _transfer, gpu_sweeps


@pytest.fixture(params=["numpy", "gpu"])
def xp(request):
    if request.param == "numpy":
        return np
    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount() == 0:
            pytest.skip("No GPU device")
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip("GPU driver unavailable")
    return cp


def packed(w, left):
    ldim, _, r = w.shape
    w = w.reshape(ldim, 2, 2, r)
    return (
        w.transpose(3, 2, 1, 0).reshape(-1, ldim)
        if left
        else w.transpose(0, 2, 1, 3).reshape(-1, r)
    )


@pytest.mark.parametrize("left", [True, False])
@pytest.mark.parametrize("real", [True, False])
def test_transfer_matches_dense(xp, left, real, rng):
    dtype = np.float64 if real else np.complex128
    # The first three channels form a run of identities. The rest include
    # an off-diagonal Pauli with a signed or imaginary coefficient and a
    # repeated, non-adjacent source.
    weights = np.zeros((7, 2, 2, 6), dtype=dtype)
    for i in range(3):
        weights[i, :, :, i] = np.eye(2)
    weights[3, :, :, 4] = [[0, 1], [1, 0]]
    weights[4, :, :, 5] = np.diag([-0.7, 0.7])
    weights[5, :, :, 0] = np.array([[0, 1], [-1, 0]]) * (-1.5 if real else -1j)
    weights[6, :, :, 3] = np.eye(2) * (2.0 if real else 0.3 + 0.4j)
    w = weights.reshape(-1, 6)
    plan = _transfer.compile_transfer(w)
    assert plan is not None and plan.runs[0].stop == 3

    def draw(shape):
        a = rng.normal(size=shape)
        return xp.asarray(a if real else a + 1j * rng.normal(size=shape))

    env = draw((6, 11, 11))
    site = draw((11, 2, 7) if left else (7, 2, 11))
    original = site.copy()
    expected = gpu_sweeps._advance(gpu_sweeps._project(env, xp.asarray(w), left), site, left)
    result = _transfer.advance(xp, plan, env, site, left)
    assert result.dtype == expected.dtype and result.flags.c_contiguous
    xp.testing.assert_allclose(result, expected, rtol=1e-12, atol=2e-12)
    xp.testing.assert_array_equal(site, original)


@pytest.mark.parametrize("left", [True, False])
def test_transfer_mpo(left, rng):
    h = mq.OperatorMPO.pauli_sum([(1.2, "XIIX"), (-0.7, "IZZI"), (0.35, "IYYI"), (-0.2, "ZIZI")])
    for block in h.tensors()[1:-1]:
        w = packed(block, left)
        plan = _transfer.compile_transfer(w)
        assert plan is not None
        env = rng.normal(size=(w.shape[1], 6, 6))
        a = rng.normal(size=(6, 2, 9) if left else (9, 2, 6))
        reference = gpu_sweeps._advance(gpu_sweeps._project(env, w, left), a, left)
        np.testing.assert_allclose(
            _transfer.advance(np, plan, env, a, left), reference, rtol=1e-12, atol=2e-12
        )
    xxz = mq.OperatorMPO.xxz(6)
    assert _transfer.compile_transfer(packed(xxz.tensors()[2], left)) is None


def test_transfer_rejects_inexact_paulis():
    a = np.zeros((4, 2))
    a[0, 0] = a[3, 0] = 1.0
    assert _transfer.compile_transfer(a) is not None
    for i, j in [(1, 0), (0, 1), (3, 0)]:
        b = a.copy()
        b[i, j] = np.nextafter(b[i, j], 2)
        assert _transfer.compile_transfer(b) is None
    assert _transfer.compile_transfer(np.zeros_like(a)) is None
    assert _transfer.compile_transfer(np.full_like(a, np.nan)) is None
