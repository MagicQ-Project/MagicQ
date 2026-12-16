"""Validate projector splitting, endianness and Schmidt truncation on CPU, CUDA and ROCm."""

from functools import reduce
from types import SimpleNamespace

import numpy as np
import pytest

import magicq as mq
from magicq.gpu_evolution import GpuMPS
from magicq import gpu_sweeps as gs


@pytest.fixture(params=["numpy", "cuda", "rocm"])
def backend(request):
    if request.param != "numpy":
        cp = pytest.importorskip("cupy")
        try:
            if (
                cp.cuda.runtime.is_hip != (request.param == "rocm")
                or not cp.cuda.runtime.getDeviceCount()
            ):
                pytest.skip("Requested GPU device unavailable")
        except cp.cuda.runtime.CUDARuntimeError:
            pytest.skip("GPU driver unavailable")
    return request.param


def cpu(state):
    return state.to_cpu() if isinstance(state, GpuMPS) else state


def test_xxz(backend):
    h = mq.OperatorMPO.xxz(8)
    x = mq.MPS.product("01010101")
    opt = mq.DmrgOptions(4, 32, 1.0e-10, mq.Truncation(16, 1e-12))
    expected = mq.dmrg(h, x, opt)
    y = gs.dmrg(h, x, max_bond=16, backend=backend)
    assert isinstance(y.state, GpuMPS if backend != "numpy" else mq.MPS)
    assert y.sweep_converged
    assert y.largest_bond == 16
    assert y.max_local_residual < 1e-8
    assert y.sweep_energies[-1] == pytest.approx(expected.sweep_energies[-1], abs=1e-10)
    assert h.expectation(cpu(y.state)) == pytest.approx(-3.37493259868789, abs=1e-10)
    assert h.expectation(x) == pytest.approx(-1.75, abs=1e-14)
    # Reuse the output directly. Its center must really be at site zero.
    before = cpu(y.state).state().amplitudes()
    post = mq.OperatorMPO.xxz(8, 0.33)
    t = gs.tdvp(post, y.state, 0.15, 2, max_bond=16, backend=backend)
    ref = mq.tdvp(
        post, expected.state, 0.15, 2, mq.TdvpOptions(truncation=mq.Truncation(16, 1e-12))
    )
    np.testing.assert_allclose(t.energies, ref.energies, atol=2e-9, rtol=0)
    np.testing.assert_allclose(cpu(y.state).state().amplitudes(), before, atol=1e-13)
    assert abs(
        np.vdot(cpu(t.state).state().amplitudes(), ref.state.state().amplitudes())
    ) == pytest.approx(1, abs=1e-9)


def test_complex_hamiltonian(backend):
    # Full-rank random state at six sites makes the two-site projector
    # integrator exact to Krylov and rounding error if there is no truncation.
    rng = np.random.default_rng(0)
    x = rng.normal(size=64) + 1j * rng.normal(size=64)
    x /= np.linalg.norm(x)
    psi = mq.MPS.from_state(mq.State(x))
    p = {
        "I": np.eye(2),
        "X": np.array([[0, 1], [1, 0]]),
        "Y": np.array([[0, -1j], [1j, 0]]),
        "Z": np.diag([1, -1]),
    }
    terms = [(0.2, "YIIIZX"), (0.8, "IZXIYI"), (-0.41, "IIYXZI"), (0.7, "ZIIIXY"), (0.3, "IIYIII")]
    op = mq.OperatorMPO.pauli_sum(terms)
    mat = sum(v * reduce(np.kron, [p[s] for s in word[::-1]]) for v, word in terms)
    ev, u = np.linalg.eigh(mat)
    dt = 0.07
    exact = u @ (np.exp(-2j * dt * ev) * (u.conj().T @ x))
    out = gs.tdvp(op, psi, dt, 2, cutoff=0, backend=backend)
    assert out.times == [0.0, dt, 2 * dt]
    assert out.discarded_weight_sum == 0.0
    np.testing.assert_allclose(out.energies, np.vdot(x, mat @ x), atol=1e-10, rtol=0)
    np.testing.assert_allclose(cpu(out.state).state().amplitudes(), exact, atol=1e-10, rtol=0)
    back = gs.tdvp(op, out.state, -dt, 2, cutoff=0, backend=backend)
    np.testing.assert_allclose(cpu(back.state).state().amplitudes(), x, atol=1e-10, rtol=0)


def test_truncation_and_stopping(backend):
    h = mq.OperatorMPO.ising(8, 1.24)
    x = mq.MPS.product("0" * 8)
    run = gs.dmrg(h, x, sweeps=5, max_bond=3, early_stop=False, backend=backend)
    assert len(run.sweep_energies) == 5
    assert run.largest_bond == 3
    assert 0 < run.last_discarded_weight_sum < 1.0
    t = gs.tdvp(h, x, 0.25, 3, max_bond=2, backend=backend)
    ref = mq.tdvp(h, x, 0.25, 3, mq.TdvpOptions(truncation=mq.Truncation(2, 1e-12)))
    assert t.largest_bond == 2
    assert t.discarded_weight_sum > 0.0
    assert t.discarded_weight_sum == pytest.approx(ref.discarded_weight_sum, abs=1e-10)
    np.testing.assert_allclose(
        cpu(t.state).state().amplitudes(), ref.state.state().amplitudes(), atol=1e-10, rtol=0
    )


def test_validation():
    h = mq.OperatorMPO.xxz(4)
    x = mq.MPS.product("0101")
    for controls in [
        {"sweeps": 0},
        {"cutoff": 1.0},
        {"max_bond": -1},
        {"krylov_dimension": 1},
        {"local_restarts": 0},
        {"initial_jitter": -1.0},
        {"tolerance": np.nan},
    ]:
        with pytest.raises(ValueError):
            gs.dmrg(h, x, backend="numpy", **controls)
    with pytest.raises(ValueError):
        gs.tdvp(h, x, 0.1, 0, backend="numpy")
    with pytest.raises(ValueError):
        gs.tdvp(h, x, np.inf, 1, backend="numpy")
    with pytest.raises(ValueError):
        gs.dmrg(h, mq.MPS.product("0"), backend="numpy")
    with pytest.raises(ValueError):
        gs.dmrg(h, x, backend="cpu")
    tensors = h.tensors()
    tensors[0] *= 1j
    with pytest.raises(ValueError, match="Hermitian"):
        gs.dmrg(mq.OperatorMPO(tensors), x, backend="numpy")


def test_gpu_nonzero_center(backend):
    if backend == "numpy":
        pytest.skip("Requires a GPU-resident MPS")
    x = GpuMPS.product("010101").tebd_xxz(0.1, 1)
    h = mq.OperatorMPO.ising(6, 0.43)
    expected = x.to_cpu().state().amplitudes()
    result = gs.tdvp(h, x, 0.0, 1, cutoff=0.0, backend=backend)
    np.testing.assert_allclose(result.state.to_cpu().state().amplitudes(), expected, atol=1e-12)
    with pytest.raises(ValueError, match="to_cpu"):
        gs.dmrg(h, x, backend="numpy")


@pytest.mark.parametrize("name,other", [("cuda", "rocm"), ("rocm", "cuda")])
def test_runtime_routing(monkeypatch, name, other):
    xp = SimpleNamespace(cuda=SimpleNamespace(runtime=SimpleNamespace(is_hip=name == "rocm")))
    monkeypatch.setattr(gs, "_xp", lambda: xp)
    assert gs._backend(name) is xp
    with pytest.raises(RuntimeError, match="does not match"):
        gs._backend(other)
    assert gs._use_cuda_kernels(xp, 100) == (name == "cuda")
    assert not gs._use_cuda_kernels(xp, 16385)
    assert not gs._use_cuda_kernels(np, 100)


@pytest.mark.parametrize("real", [True, False])
def test_cuda_reorthogonalization(real):
    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.is_hip or not cp.cuda.runtime.getDeviceCount():
            pytest.skip("CUDA device unavailable")
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip("CUDA driver unavailable")
    rng = np.random.default_rng(7)
    for n in (49, 128, 513, 16384):
        image = rng.standard_normal(n) + 1j * rng.standard_normal(n)
        q, _ = np.linalg.qr(rng.standard_normal((n, 9)) + 1j * rng.standard_normal((n, 9)))
        basis = cp.asarray(np.ascontiguousarray(q.T))
        if real:
            image = image.real.copy()
            q, _ = np.linalg.qr(q.real)
            basis = cp.asarray(np.ascontiguousarray(q.T))
        kernel = gs._Reorth(cp, 9, n, real)
        for k in (1, 8, 9):
            prev = cp.asnumpy(basis[:k])
            alpha = np.vdot(prev[-1], image)
            z = image.copy()
            for _ in range(2):
                z -= (prev.conj() @ z) @ prev
            ab = cp.zeros((9, 2), dtype=cp.complex128)
            gpu_image = cp.asarray(image)
            kernel(basis, gpu_image, ab, k)
            np.testing.assert_allclose(
                cp.asnumpy(ab[k - 1]), [alpha, np.linalg.norm(z)], atol=1e-11, rtol=0
            )
            np.testing.assert_allclose(cp.asnumpy(gpu_image), z, atol=1e-11, rtol=0)
            if k < 9:
                np.testing.assert_allclose(
                    cp.asnumpy(basis[k]), z / np.linalg.norm(z), atol=1e-11, rtol=0
                )
            basis = cp.asarray(np.ascontiguousarray(q.T))


def test_batch_sweeps(backend):
    state = mq.MPS.product("0101")
    jobs = [(mq.OperatorMPO.xxz(4, z), state) for z in (0.5, 1.0, 0.7)]
    results = gs.batch_dmrg(jobs, backend=backend, sweeps=3, initial_jitter=0)
    for (h, _), result in zip(jobs, results):
        assert isinstance(result.state, mq.MPS)
        assert h.expectation(result.state).real == pytest.approx(
            mq.dmrg(h, state).sweep_energies[-1], abs=1e-10
        )
    evolved = gs.batch_tdvp(jobs, 0.07, 2, backend=backend)
    for (h, _), result in zip(jobs, evolved):
        assert isinstance(result.state, mq.MPS)
        assert result.energies[0] == pytest.approx(h.expectation(state).real)
        assert result.energies[-1] == pytest.approx(h.expectation(result.state).real)
    with pytest.raises(ValueError):
        gs.batch_dmrg([], backend=backend)


@pytest.mark.parametrize("a,b", [(8, 8), (32, 64), (64, 32), (64, 64)])
def test_action(a, b):
    rng = np.random.default_rng(87)

    def rand(*shape):
        return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)

    left, right, v = rand(3, a, a), rand(3, b, b), rand(a, b)
    op = gs._Local(np, left, right, False)
    expected = sum(x @ v @ y.T for x, y in zip(left, right))
    np.testing.assert_allclose(op.action(v.ravel()).reshape(a, b), expected, atol=2e-11, rtol=1e-12)


def test_exact_real_gauge():
    h = mq.OperatorMPO.xxz(5, 0.37)
    weights = h.tensors()
    assert any(w.imag.any() for w in weights)
    gauged = gs._real_gauge(weights)
    assert gauged is not None and all(w.dtype == np.float64 for w in gauged)
    # Contract the MPO channels directly in its native physical convention.
    np.testing.assert_array_equal(
        reduce(lambda a, b: np.tensordot(a, b, axes=1), weights),
        reduce(lambda a, b: np.tensordot(a, b, axes=1), gauged),
    )
    weights[0][0, 0, 0] += 1e-200j
    assert gs._real_gauge(weights) is None
    odd = mq.OperatorMPO.pauli_sum([(1.0, "YII")])
    assert gs._real_gauge(odd.tensors()) is None


def test_real_dmrg(backend):
    h = mq.OperatorMPO.xxz(8, 0.37)
    seed = mq.MPS.product("01" * 4)
    if backend != "numpy":
        seed = GpuMPS.product("01" * 4)
    options = dict(sweeps=4, initial_jitter=0, backend=backend, max_bond=16)
    fast = gs.dmrg(h, seed, **options)
    reference = gs.dmrg(h, seed, real_if_possible=False, **options)
    assert fast.sweep_energies[-1] == pytest.approx(reference.sweep_energies[-1], abs=1e-10)
    assert fast.max_local_residual < 1e-8
    assert fast.largest_bond == reference.largest_bond
    x = cpu(fast.state).state().amplitudes()
    y = cpu(reference.state).state().amplitudes()
    assert abs(np.vdot(x, y)) == pytest.approx(1, abs=1e-10)
    if backend != "numpy":
        assert all(t.dtype == np.complex128 for t in fast.state._sites)


def test_dmrg_complex_fallback(backend):
    # A single Y operator has a genuinely imaginary eigenvector. The
    # Hamiltonian and start can independently require complex arithmetic.
    seed = mq.MPS.product("0101")
    h = mq.OperatorMPO.pauli_sum([(1.0, "YIII"), (0.2, "IIIX")])
    solved = gs.dmrg(h, seed, backend=backend, initial_jitter=0)
    assert h.expectation(cpu(solved.state)) == pytest.approx(-1.2, abs=1e-11)
    if backend == "numpy":
        kw = dict(backend="numpy", max_bond=8, cutoff=0, dimension=8, tol=1e-10)
        real = mq.OperatorMPO.xxz(4)
        for op, state, jitter, dtype in [
            (real, seed, 0, np.float64),
            (real, seed, 0.001, np.complex128),
            (h, seed, 0, np.complex128),
            (real, solved.state, 0, np.complex128),
        ]:
            sweep = gs._Sweep(op, state, **kw, jitter=jitter, real_if_possible=True)
            assert all(t.dtype == dtype for t in sweep.sites)


def test_streaming_action(backend):
    xp = gs._backend(backend)
    rng = np.random.default_rng(71)

    def rand(*shape):
        return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)

    left, right, v = rand(5, 29, 29), rand(5, 33, 33), rand(29, 33)
    expected = sum(x @ v @ y.T for x, y in zip(left, right))
    op = gs._Local(xp, xp.asarray(left), xp.asarray(right), False)
    # Exercise the large-bond path without requiring a 64 MiB test fixture.
    op.packed, op.stream = False, True
    actual = gs._host(op.action(xp.asarray(v.ravel()))).reshape(v.shape)
    np.testing.assert_allclose(actual, expected, atol=2e-11, rtol=1e-12)
