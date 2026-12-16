"""Compatibility, device selection and numerical checks for the spin workflow."""

import json

import numpy as np
import pytest

import magicq as mq


def test_report(monkeypatch):
    from magicq import frontend

    actual = frontend.import_module

    def missing(name):
        if name in {"torch", "cupy"}:
            raise ImportError(name)
        return actual(name)

    monkeypatch.setattr(frontend, "import_module", missing)
    report = mq.diagnostics()
    assert report["magicq"] == mq.__version__ and report["cpu"]
    assert "cuda13" in report["cupy"]["hint"]
    assert json.loads(json.dumps(report))["torch"]["error"] == "torch"


@pytest.mark.parametrize("device", ["auto", "cpu", "numpy"])
def test_frontend_and_native(device):
    h = mq.models.xxz(8)
    x = mq.MPS.product("01" * 4)
    opt = mq.DmrgOptions(6, 32, 1e-10, mq.Truncation(16, 1e-12))
    legacy = mq.dmrg(hamiltonian=h, initial=x, options=opt)
    assert isinstance(legacy, mq.GroundState)
    assert isinstance(mq.dmrg(h, x), mq.GroundState)
    r = mq.dmrg(h, chi=16, device=device)
    assert r.device == ("cpu" if device == "auto" else device)
    assert r.energy == pytest.approx(-3.37493259868789, abs=1e-9)
    assert r.energy == pytest.approx(legacy.sweep_energies[-1], abs=1e-9)
    assert r.entanglement() == pytest.approx(legacy.state.entanglement_entropy(4), abs=1e-8)
    expected = mq.moments(legacy.state.reduced([3, 4])).witness2
    assert r.magic() == pytest.approx(expected, abs=1e-8)
    assert r.magic([7, 1]) == pytest.approx(mq.moments(r.state.reduced([7, 1])).witness2)
    assert r.raw.sweep_converged and r.raw.last_discarded_weight_sum >= 0


def test_odd_and_custom_seed():
    h = mq.models.ising(5, field=1.25)
    r = mq.dmrg(h, mq.MPS.product("00000"), chi=4)
    assert r.entanglement() == pytest.approx(r.entanglement(2))
    assert r.magic() == pytest.approx(r.magic([1, 2]))
    for q in ([2, 2], [], [-1], [5], [0, 1, 2]):
        with pytest.raises(ValueError):
            r.magic(q)
    for cut in (0, 5):
        with pytest.raises(ValueError):
            r.entanglement(cut)
    with pytest.raises(TypeError, match="DmrgOptions"):
        mq.dmrg(h, mq.MPS.product("00000"), mq.DmrgOptions(), chi=8)
    for kw in [
        dict(chi=0),
        dict(sweeps=-1),
        dict(cutoff=np.nan),
        dict(tolerance=0),
        dict(device="gpu"),
    ]:
        with pytest.raises(ValueError):
            mq.dmrg(h, **kw)


def test_no_silent_fallback(monkeypatch):
    from magicq import gpu_sweeps

    def missing(name):
        raise ImportError(name)

    monkeypatch.setattr(gpu_sweeps, "_backend", missing)
    with pytest.raises(RuntimeError, match="cuda12"):
        mq.dmrg(mq.models.xxz(4), device="cuda")
    with pytest.raises(RuntimeError, match="HIP"):
        mq.dmrg(mq.models.xxz(4), device="rocm")


def test_torch_gradient():
    torch = pytest.importorskip("torch")
    d = torch.tensor(0.75, dtype=torch.float64, requires_grad=True)
    r = mq.dmrg(mq.models.xxz(6, d, exchange=1.2), chi=8, sweeps=3)
    assert r.device == "torch"

    def solve(delta):
        return mq.dmrg(mq.models.xxz(6, delta, exchange=1.2), chi=8)

    ref = solve(0.75)
    for name in ("energy", "magic", "entanglement"):

        def read(run, name=name):
            return run.energy if name == "energy" else getattr(run, name)()

        v = read(r)
        assert v.item() == pytest.approx(read(ref), abs=2e-8)
        (g,) = torch.autograd.grad(v, d, retain_graph=True)
        fd = (read(solve(0.7501)) - read(solve(0.7499))) / 0.0002
        assert g.item() == pytest.approx(fd, abs=2e-5)


def test_visible_gpu():
    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount() == 0:
            pytest.skip("No visible device")
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip("No usable driver")
    kind = "rocm" if cp.cuda.runtime.is_hip else "cuda"
    model = mq.models.xxz(6)
    r = mq.dmrg(model, chi=8, device=kind)
    ref = mq.dmrg(model, chi=8)
    assert r.device == kind
    assert r.energy == pytest.approx(ref.energy, abs=1e-9)
    assert float(r.entanglement()) == pytest.approx(ref.entanglement(), abs=1e-8)
    assert float(r.magic()) == pytest.approx(ref.magic(), abs=1e-8)
