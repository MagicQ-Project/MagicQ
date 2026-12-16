"""Device CTMRG and the explicit NumPy execution path share one contraction order."""

import numpy as np
import pytest

import magicq as mq
from magicq import gpu_ctm


@pytest.fixture(params=["numpy", "cupy"])
def backend(request):
    if request.param == "numpy":
        return "numpy", np
    cp = pytest.importorskip("cupy")
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip("GPU unavailable")
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip("GPU driver unavailable")
    return ("rocm" if cp.cuda.runtime.is_hip else "cuda"), cp


def host(x):
    return x if isinstance(x, np.ndarray) else x.get()


def test_alternating_complex_product(backend):
    name, xp = backend
    a, b = np.array([1, 1j]), np.array([0, 1, 2j])
    tensors = [v.reshape(1, 1, 1, 1, -1) for v in (a, b, a)]
    cell = mq.UnitCellIPEPS(1, 3, tensors)
    result = gpu_ctm.ctmrg(cell, backend=name)
    assert result.backend == name
    assert result.converged and result.largest_bond == 1 and result.residual == 0
    assert result.iterations == 4  # three stable sweeps for a three-column cell
    for i, v in enumerate((a, b, a)):
        expected = np.outer(v, v.conj()) / np.vdot(v, v)
        actual = result.density(0, i)
        assert isinstance(actual, xp.ndarray) and actual.dtype == xp.complex128
        np.testing.assert_allclose(host(actual), expected, atol=1e-12)
    with pytest.raises(IndexError):
        result.density(0, -1)
    with pytest.raises(IndexError):
        result.density(1, 0)


@pytest.mark.parametrize(
    "shapes",
    [
        [(2, 2, 2, 2, 2)] * 4,
        [(1, 2, 2, 2, 2), (2, 2, 2, 2, 3), (2, 2, 1, 2, 3), (2, 2, 2, 2, 2)],
    ],
)
def test_complex_unit_cell_against_cpp(backend, shapes):
    rng = np.random.default_rng(823)
    cell = mq.UnitCellIPEPS(2, 2, [rng.normal(size=s) + 1j * rng.normal(size=s) for s in shapes])
    result = gpu_ctm.ctmrg(cell, chi=7, iterations=3, tolerance=0, backend=backend[0])
    assert result.iterations == 3 and not result.converged
    assert 0 < result.min_relative_gap <= 1
    assert result.largest_bond == 7
    assert result.hermiticity_error < 1e-11
    eigenvalues = []
    for y, x in np.ndindex(2, 2):
        reference = cell.ctmrg_density(y, x, 7, 3, 0)
        np.testing.assert_allclose(host(result.density(y, x)), reference.data, atol=2e-10, rtol=0)
        assert result.residual == pytest.approx(reference.residual, abs=2e-10, rel=0)
        eigenvalues.append(reference.min_eigenvalue)
    assert result.min_eigenvalue == pytest.approx(min(eigenvalues), abs=2e-10, rel=0)


def test_ising_fixed_point(backend):
    k, h = 0.12, 0.18
    f = np.array([[np.sqrt(np.cosh(k / 2)), s * np.sqrt(np.sinh(k / 2))] for s in (1, -1)])
    t = np.einsum("su,sl,sd,sr,s->uldrs", f, f, f, f, np.exp(np.array([h, -h]) / 2))
    cell = mq.UnitCellIPEPS(1, 1, [t])
    result = gpu_ctm.ctmrg(cell, chi=4, iterations=30, tolerance=1e-8, backend=backend[0])
    assert result.converged and result.residual <= 1e-8
    assert result.iterations < 30
    # A separate real, reflection-symmetric solver supplies the physical check.
    reference = mq.IPEPS.ising(k, h).ctmrg(chi=8, tolerance=1e-10)
    rho = host(result.density(0, 0))
    np.testing.assert_allclose(
        [2 * rho[1, 0], rho[0, 0] - rho[1, 1]], [reference.x, reference.z], atol=1e-7, rtol=0
    )


def test_checkerboard_local_magic(backend):
    """Opposite phase rotations change the sign of Y and preserve local magic."""
    spin = np.array([1.0, -1.0])
    f = np.stack([np.full(2, np.sqrt(np.cosh(0.06))), spin * np.sqrt(np.sinh(0.06))], axis=1)
    v = np.exp((0.18 + 0.3j) * spin / 2)
    a = np.einsum("su,sl,sd,sr,s->uldrs", f, f, f, f, v)
    cell = mq.UnitCellIPEPS(2, 2, [a, a.conj(), a.conj(), a])
    result = gpu_ctm.ctmrg(cell, chi=4, iterations=32, backend=backend[0])
    assert result.converged
    rho = host(result.density(0, 0))
    np.testing.assert_allclose(rho.conj(), host(result.density(0, 1)), atol=1e-10, rtol=0)
    assert 2 * rho[1, 0].imag == pytest.approx(-0.2743906358, abs=1e-9)
    assert mq.moments(rho).witness2 == pytest.approx(0.1864700923, abs=1e-9)


def test_split_multiplet_is_not_convergence(backend):
    # The two GHZ sectors have identical weight. Cutting between them yields a
    # spurious fixed point even though its normalized corner spectra are stable.
    t = np.zeros((2,) * 5, dtype=complex)
    t[0, 0, 0, 0, 0] = t[1, 1, 1, 1, 1] = 1
    cell = mq.UnitCellIPEPS(1, 1, [t])
    split = gpu_ctm.ctmrg(cell, chi=1, backend=backend[0])
    assert split.residual < 1e-10 and split.min_relative_gap < 1e-10
    assert not split.converged
    whole = gpu_ctm.ctmrg(cell, chi=2, backend=backend[0])
    assert whole.converged
    np.testing.assert_allclose(host(whole.density(0, 0)), np.eye(2) * 0.5, atol=1e-12)


def test_validation_before_allocation():
    cell = mq.UnitCellIPEPS(1, 1, [np.ones((1, 1, 1, 1, 2), complex)])
    for bad in (
        {"chi": 0},
        {"iterations": 0},
        {"tolerance": -1},
        {"tolerance": float("nan")},
        {"backend": "automatic"},
        {"workspace_bytes": 0},
    ):
        with pytest.raises(ValueError):
            gpu_ctm.ctmrg(cell, **bad)
    with pytest.raises(TypeError):
        gpu_ctm.ctmrg(cell, chi=2.5)
    with pytest.raises(TypeError):
        gpu_ctm.ctmrg(None)
    with pytest.raises(MemoryError, match="workspace"):
        gpu_ctm.ctmrg(cell, chi=10**9)


def test_incompatible_occupied_virtual_indices():
    # The nonzero amplitude takes virtual input 0 to output 1 at every site,
    # giving zero norm on a periodic lattice despite a nonzero local tensor.
    t = np.zeros((1, 2, 1, 2, 2), complex)
    t[0, 0, 0, 1, 0] = 1
    with pytest.raises(ValueError, match="singular CTM"):
        gpu_ctm.ctmrg(mq.UnitCellIPEPS(1, 1, [t]), backend="numpy")


def test_missing_backend_never_falls_back(monkeypatch):
    cell = mq.UnitCellIPEPS(1, 1, [np.ones((1, 1, 1, 1, 2), complex)])

    def unavailable(name):
        raise ImportError(name)

    monkeypatch.setattr(gpu_ctm, "import_module", unavailable)
    with pytest.raises(ImportError, match="CuPy"):
        gpu_ctm.ctmrg(cell)


def _cells():
    return [
        mq.UnitCellIPEPS(1, 1, [np.array([1, 1j * i]).reshape(1, 1, 1, 1, -1)]) for i in range(5)
    ]


def test_batch_order(backend):
    name, xp = backend
    cells = _cells()
    if name == "numpy":
        devices = None
    else:
        devices = list(reversed(range(min(xp.cuda.runtime.getDeviceCount(), 2))))
        before = xp.cuda.runtime.getDevice()
    out = gpu_ctm.batch_ctmrg(cells, chi=3, devices=devices, backend=name)
    if name != "numpy":
        assert before == xp.cuda.runtime.getDevice()
    assert len(out) == len(cells)
    for result, cell in zip(out, cells):
        assert result.converged and result.backend == name
        assert isinstance(result.density(0, 0), np.ndarray)
        np.testing.assert_allclose(result.density(0, 0), cell.ctmrg_density(0, 0).data, atol=1e-12)


def test_batch_validation():
    with pytest.raises(ValueError):
        gpu_ctm.batch_ctmrg([])
    with pytest.raises(TypeError):
        gpu_ctm.batch_ctmrg([None])
    with pytest.raises(ValueError):
        gpu_ctm.batch_ctmrg(_cells(), devices=[0], backend="numpy")


def test_batch_dispatch_with_simulated_devices(monkeypatch):
    """Exercise scheduling and data order on CPU without claiming GPU coverage."""
    from contextlib import nullcontext
    from threading import local
    from types import SimpleNamespace

    thread = local()
    assigned = {}
    cells = _cells()
    actual = gpu_ctm.ctmrg

    class Device:
        def __init__(self, device):
            self.device = device

        def __enter__(self):
            thread.device = self.device

        def __exit__(self, *args):
            del thread.device

    def simulate(cell, *args, **kwargs):
        assigned[id(cell)] = thread.device
        kwargs["backend"] = "numpy"
        return actual(cell, *args, **kwargs)

    def stream(**kwargs):
        return nullcontext(SimpleNamespace(synchronize=lambda: None))

    cuda = SimpleNamespace(
        runtime=SimpleNamespace(getDeviceCount=lambda: 2), Device=Device, Stream=stream
    )
    monkeypatch.setattr(
        gpu_ctm,
        "_arrays",
        lambda backend: (
            np if backend == "numpy" else SimpleNamespace(cuda=cuda, asnumpy=np.asarray)
        ),
    )
    monkeypatch.setattr(gpu_ctm, "ctmrg", simulate)
    out = gpu_ctm.batch_ctmrg(cells, devices=[1, 0])
    assert [assigned[id(cell)] for cell in cells] == [1, 1, 0, 0, 0]
    for result, cell in zip(out, cells):
        np.testing.assert_allclose(result.density(0, 0), cell.ctmrg_density(0, 0).data, atol=1e-12)
