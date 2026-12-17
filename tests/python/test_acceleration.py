"""Cross-device API contracts and adversarial layouts."""

import numpy as np
import pytest

import magicq as mq


def test_measure_and_scan():
    state = mq.State.plus(3)
    mq.Circuit(3).t(1).cnot(1, 2).apply(state)
    m = mq.measure(state)
    scan = mq.noise_scan(state, np.linspace(0, 1, 101))
    assert scan.backend == "cpu"
    for i, p in enumerate(scan.p):
        rho = mq.Density.pure(state)
        for q in range(3):
            rho.depolarize(q, p)
        expected = mq.moments(rho)
        assert scan.witness2[i] == pytest.approx(expected.witness2, abs=1e-12)
        assert mq.terminal_depolarization(m, p).purity == pytest.approx(expected.purity)
    with pytest.raises(ValueError):
        mq.measure(state, device="other")
    for p in ([], [np.nan], [-1], [2]):
        with pytest.raises(ValueError):
            mq.noise_scan(state, p)


@pytest.fixture
def cuda():
    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.is_hip or cp.cuda.runtime.getDeviceCount() == 0:
            pytest.skip("No GPU")
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip("No CUDA driver")
    return cp


@pytest.mark.parametrize("n", [1, 3, 7, 11, 12, 13])
def test_gpu_exact(cuda, n):
    from magicq import gpu

    rng = np.random.default_rng(27)
    d = 2**n
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v /= np.linalg.norm(v)
    buf = cuda.asarray(v)
    ref = mq.measure(v)
    m = mq.measure(buf, workspace_bytes=4 << 20)
    assert float(gpu.sre2(buf)) == pytest.approx(ref.sre2, abs=1e-10)
    for name in ("weight_second", "weight_fourth", "purity", "witness2"):
        np.testing.assert_allclose(
            getattr(m, name).get(), getattr(ref, name), rtol=1e-10, atol=1e-12
        )
    with pytest.raises(MemoryError):
        gpu.moments(buf, workspace_bytes=1)
    with pytest.raises(TypeError):
        gpu.moments(buf.astype(cuda.complex64))
    if n <= 7:
        r = 0.8 * np.outer(v, v.conj()) + 0.2 * np.eye(d) / d
        states = np.stack([r, r.conj(), np.eye(d) / d])
        actual = gpu.moments(cuda.asarray(states), kind="density")
        np.testing.assert_allclose(
            gpu.fourth_moment(cuda.asarray(states), kind="density").get(),
            actual.fourth_moment.get(),
            atol=1e-12,
        )
        expected = mq.batch_moments(states, kind="density")
        np.testing.assert_allclose(
            actual.witness2.get(), [e.witness2 for e in expected], atol=1e-11
        )
        np.testing.assert_allclose(
            mq.noise_scan(v, [0, 0.1, 1], device="cuda").witness2,
            mq.noise_scan(v, [0, 0.1, 1]).witness2,
            atol=1e-11,
        )


def test_gpu_rejects_invalid(cuda):
    from magicq import gpu

    for a in (np.diag([1.5, -0.5]), [[1, 1], [0, 0]], [2, 0], [np.nan, 0]):
        with pytest.raises(ValueError):
            gpu.moments(cuda.asarray(a, dtype=cuda.complex128))
    with pytest.raises(TypeError):
        gpu.moments(cuda.ones(8, dtype=cuda.complex128)[::2])


def test_noisy_scan_on_nondefault_stream(cuda):
    # A non-default stream must also cover interop with asynchronous producers.
    from magicq import gpu

    rng = np.random.default_rng(234)
    states = rng.normal(size=(3, 1024)) + 1j * rng.normal(size=(3, 1024))
    states /= np.linalg.norm(states, axis=1, keepdims=True)
    reference = mq.batch_moments(states)
    stream = cuda.cuda.Stream(non_blocking=True)
    with stream:
        buf = cuda.asarray(states)
        # Force a tail of fewer than 31 XOR rows on each input.
        m = gpu.moments(buf, kind="state", workspace_bytes=31 * 22 * 8)
        f = gpu.fourth_moment(buf, kind="state", workspace_bytes=31 * 8)
        np.testing.assert_allclose(
            m.weight_second.get(), [v.weight_second for v in reference], rtol=1e-10, atol=1e-12
        )
        np.testing.assert_allclose(f.get(), [v.fourth_moment for v in reference], rtol=1e-10)
        np.testing.assert_allclose(m.fourth_moment.get(), f.get(), rtol=1e-10)


def test_scalar_workspace_and_validation(cuda):
    from magicq import gpu

    vector = cuda.array([1j, 1.0], dtype=cuda.complex128) / np.sqrt(2)
    for budget in (8, 16, 1 << 20):
        assert float(gpu.sre2(vector, workspace_bytes=budget)) == pytest.approx(0.0, abs=1e-12)
    for bad in ([0j, 0j], [np.nan, 0j], [np.inf, 0j], [0j, 1j, 0j]):
        with pytest.raises(ValueError):
            gpu.sre2(cuda.asarray(bad, dtype=cuda.complex128))


@pytest.mark.parametrize("n,mixed", [(1, False), (2, True), (5, True), (8, False), (13, False)])
def test_gpu_support_tables(cuda, n, mixed):
    from magicq import gpu

    rng = np.random.default_rng(7283 + n)
    d = 1 << n
    a = rng.normal(size=d) + 1j * rng.normal(size=d)
    a /= np.linalg.norm(a)
    if mixed:
        a = 0.77 * np.outer(a, a.conj()) + 0.23 * np.eye(d) / d
    expected = mq.support_moments(a)
    buf = cuda.asarray(a)
    result = gpu.support_moments(buf, workspace_bytes=1 << 22)
    assert result.qubits == n
    before = result.bins.copy()
    for p in ([], [1.0] * n, rng.random(n).tolist()):
        got = result.moments(p)
        ref = expected.moments(p)
        for name in ("purity", "fourth_moment", "sre2", "witness2"):
            np.testing.assert_allclose(
                getattr(got, name).get(), [getattr(r, name) for r in ref], rtol=0, atol=1e-10
            )
    np.testing.assert_array_equal(before.get(), result.bins.get())
    if n < 10:
        tiny = gpu.subsystem_moments(buf, workspace_bytes=16 * d)
        np.testing.assert_allclose(tiny.purity.get(), result.moments().purity.get(), atol=1e-12)
    with pytest.raises(MemoryError):
        gpu.support_moments(buf, workspace_bytes=16 * d - 1)
    for invalid in ([np.nan] * n, [1.01] * n, [0.3] * (n + 1)):
        with pytest.raises(ValueError):
            result.moments(invalid)
