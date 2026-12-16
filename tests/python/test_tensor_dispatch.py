"""The convenience API must never silently discard gradients."""

import numpy as np
import pytest

import magicq as mq

t = pytest.importorskip("torch")


@pytest.mark.parametrize("device", ["cpu", "cuda", "mps"])
def test_measure_dispatch(device):
    if device == "cuda" and not t.cuda.is_available():
        pytest.skip("No NVIDIA or AMD GPU")
    if device == "mps" and not t.backends.mps.is_available():
        pytest.skip("No Metal GPU")
    psi = mq.State.plus(2)
    mq.Circuit(2).t(0).cnot(0, 1).apply(psi)
    v = t.tensor(psi.amplitudes(), dtype=t.complex64, device=device, requires_grad=True)
    r = mq.measure(v)
    assert r.purity.device == v.device
    assert r.sre2.item() == pytest.approx(mq.moments(psi).sre2, abs=2e-6)
    r.sre2.backward()
    assert v.grad is not None and t.isfinite(v.grad).all()
    with pytest.raises(ValueError, match="gradient"):
        mq.noise_scan(v, [0.1])
    p = [0.0, 0.1, 1.0]
    scan = mq.noise_scan(v.detach(), p, device="torch")
    np.testing.assert_allclose(scan.witness2, mq.noise_scan(psi, p).witness2, atol=2e-6)
    with pytest.raises(ValueError):
        mq.measure(v, threads=1)
    with pytest.raises(TypeError):
        mq.measure(psi, device="torch")
