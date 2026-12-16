"""Exercise GPU tensor layout algebra even on CPU-only build hosts."""

import numpy as np
import pytest

import magicq as mq
from magicq import gpu_evolution as ge


@pytest.fixture(params=["numpy", "cupy"])
def xp(request, monkeypatch):
    if request.param == "numpy":
        monkeypatch.setattr(ge, "_xp", lambda: np)
        return np
    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount() == 0:
            pytest.skip("CUDA device unavailable")
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip("CUDA driver unavailable")
    return cp


def test_tebd(xp):
    bits = "0110010"
    cpu = mq.MPS.product(bits)
    ref = mq.tebd_xxz(cpu, 0.12, 4, 1.3, -0.8, mq.Truncation(6, 1e-13))
    dev = ge.GpuMPS.product(bits).tebd_xxz(0.12, 4, 1.3, -0.8, max_bond=6, cutoff=1e-13)
    assert dev.largest_bond == ref.largest_bond
    assert dev.discarded_weight_sum == pytest.approx(ref.discarded_weight_sum, abs=1e-12)
    np.testing.assert_allclose(
        dev.to_cpu().state().amplitudes(), ref.state.state().amplitudes(), atol=1e-10
    )


def test_complex_pair_and_reductions(xp):
    rng = np.random.default_rng(83)
    v = rng.normal(size=128) + 1j * rng.normal(size=128)
    v /= np.linalg.norm(v)
    psi = mq.State(v)
    dev = ge.GpuMPS(mq.MPS.from_state(psi).tensors())
    for i in (1, 5, 0):
        u = np.linalg.qr(rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)))[0]
        dev.apply_pair(i, u)
        psi.apply(mq.Gate([i, i + 1], np.ascontiguousarray(u)))
    rho = mq.Density.pure(psi)
    for keep in ([], [1], [0, 1], [4, 3, 2], [0, 6], [2, 0, 5, 3]):
        out = dev.reduced(keep)
        assert isinstance(out, xp.ndarray)
        np.testing.assert_allclose(ge._host(out), rho.reduced(keep).elements(), atol=1e-10)
    np.testing.assert_allclose(dev.to_cpu().state().amplitudes(), psi.amplitudes(), atol=1e-10)


def test_rejections(xp):
    dev = ge.GpuMPS.product("01" * 40)
    with pytest.raises(ValueError):
        dev.apply_pair(1, np.zeros((4, 4)))
    with pytest.raises(ValueError):
        dev.tebd_xxz(0.3, 0)
    with pytest.raises(ValueError):
        dev.tebd_xxz(0.3, 2, cutoff=1)
    with pytest.raises(ValueError):
        dev.reduced([0, 0])
    with pytest.raises(MemoryError):
        dev.reduced(range(40))
    with pytest.raises(ValueError):
        ge.GpuMPS([np.ones((1, 2, 1))])


def test_noisy_layers(xp):
    rng = np.random.default_rng(1238)
    psi = rng.normal(size=16) + 1j * rng.normal(size=16)
    psi /= np.linalg.norm(psi)
    layers = [mq.Circuit(4).h(2).cnot(3, 0), mq.Circuit(4).t(0).cnot(1, 3)]
    probs = [0.0, 0.12, 1.0]
    out = ge.noisy_layers(psi, layers, probs)
    for k, p in enumerate(probs):
        rho = mq.Density.pure(mq.State(psi))
        for layer in layers:
            layer.apply(rho)
            for i in range(4):
                rho.depolarize(i, p)
        np.testing.assert_allclose(ge._host(out[k]), rho.elements(), atol=1e-12)
    num = ge.noisy_layers(xp.asarray(np.outer(psi, psi.conj())), layers, probs[1])
    np.testing.assert_allclose(ge._host(num), ge._host(out[1]), atol=1e-12)
    with pytest.raises(ValueError):
        ge.noisy_layers(psi, layers, -0.1)
    with pytest.raises(ValueError):
        ge.noisy_layers(np.diag([1.2, -0.2]), [], 0.0)
    with pytest.raises(TypeError):
        ge.noisy_layers(psi, [None], 0.1)
    with pytest.raises(MemoryError):
        ge.noisy_layers(psi, layers, probs, max_bytes=1000)


@pytest.mark.parametrize("n", [5, 7])
def test_complex_scattered_sites(xp, n):
    """Include both a single and a split group of depolarizing channels."""
    rng = np.random.default_rng(237)
    v = rng.normal(size=1 << n) + 1j * rng.normal(size=1 << n)
    v /= np.linalg.norm(v)
    g = np.linalg.qr(rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)))[0]
    layer = mq.Circuit(n).h(1).add(mq.Gate([n - 1, 2], np.ascontiguousarray(g)))
    rho = mq.Density.pure(mq.State(v))
    layer.apply(rho)
    for q in range(n):
        rho.depolarize(q, 0.27)
    out = ge.noisy_layers(v, [layer], 0.27)
    np.testing.assert_allclose(ge._host(out), rho.elements(), atol=1e-12, rtol=0)
