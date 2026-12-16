"""Check complex coherences and magic after a real-gauge ground-state sweep."""

import numpy as np
import pytest

import magicq as mq
from magicq import gpu, gpu_sweeps as gs


@pytest.mark.parametrize("backend", ["numpy", "cuda", "rocm"])
def test_real_dmrg_complex_quench_witness(backend, monkeypatch):
    if backend != "numpy":
        cp = pytest.importorskip("cupy")
        try:
            if (
                cp.cuda.runtime.is_hip != (backend == "rocm")
                or not cp.cuda.runtime.getDeviceCount()
            ):
                pytest.skip("Requested GPU device unavailable")
        except cp.cuda.runtime.CUDARuntimeError:
            pytest.skip("GPU driver unavailable")

    # The public state is always complex128. Check the internal precision too
    # so a fallback to complex arithmetic in both DMRG runs cannot pass.
    dtypes = []
    run = gs._Sweep.run

    def observe(solver, tau):
        dtypes.append(solver.sites[0].dtype)
        return run(solver, tau)

    monkeypatch.setattr(gs._Sweep, "run", observe)
    h = mq.OperatorMPO.xxz(6, 0.73)
    x = mq.MPS.product("010101")
    post = mq.OperatorMPO.pauli_sum([(0.72, "IIZIII"), (0.43, "IIIYII")])
    dt, steps = 0.23, 2
    keep = [3, 2]

    # Z₂ and Y₃ commute. Exact diagonalization and two local rotations
    # give an independent reference for both the phase and the witness.
    energies, vectors = np.linalg.eigh(mq.xxz_hamiltonian(6, 0.73))
    psi = mq.State(vectors[:, 0].copy())
    angle = 2 * dt * steps
    mq.Circuit(6).rz(2, 0.72 * angle).ry(3, 0.43 * angle).apply(psi)
    exact = mq.Density.pure(psi).reduced(keep)
    expected = mq.moments(exact).witness2
    stripped = mq.Density.from_matrix(exact.elements().real.astype(np.complex128))
    assert abs(expected - mq.moments(stripped).witness2) > 0.5

    def quench(real):
        dtypes.clear()
        ground = gs.dmrg(h, x, initial_jitter=0, max_bond=8, real_if_possible=real, backend=backend)
        assert set(dtypes) == {np.dtype(np.float64 if real else np.complex128)}
        assert ground.sweep_energies[-1] == pytest.approx(energies[0], abs=1e-10)
        dtypes.clear()
        evolved = gs.tdvp(post, ground.state, dt, steps, max_bond=8, cutoff=0, backend=backend)
        assert dtypes == [np.dtype(np.complex128)] * steps
        block = evolved.state.reduced(keep)
        if backend == "numpy":
            return block.elements(), mq.moments(block).witness2
        rho = cp.asnumpy(block)
        # Only the final 4x4 block needs a host witness on HIP.
        if backend == "rocm":
            return rho, mq.moments(mq.Density.from_matrix(rho)).witness2
        return rho, float(gpu.moments(block).witness2)

    fast, witness = quench(True)
    reference, forced = quench(False)
    np.testing.assert_allclose(fast, reference, atol=1e-9, rtol=0)
    np.testing.assert_allclose(fast, exact.elements(), atol=1e-9, rtol=0)
    assert witness == pytest.approx(forced, abs=1e-9)
    assert witness == pytest.approx(expected, abs=1e-9)
