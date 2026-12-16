"""Audit the long-chain benchmark without making device claims from CPU checks."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys

import numpy as np
import pytest


def _script(name):
    path = Path(__file__).resolve().parents[2] / "benchmarks" / (name + ".py")
    if not path.is_file():
        pytest.skip("Benchmark sources are excluded from standalone wheel CI tests")
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_all_bond_reference():
    chain = _script("accuracy_chain")
    assert chain.check_reference(np, 0.71) < 1e-12


def test_chain_checks():
    report = _script("accuracy_chain_report")
    header = dict(
        task="dmrg",
        backend="cuda",
        native=False,
        sites=96,
        dmrg_dtype="float64",
        energy=1e-7,
        local=1e-4,
    )
    settings = dict(
        task="dmrg",
        dtype="float64",
        device="test",
        device_id=0,
        cupy="test",
        runtime=1,
        quimb="test",
        peer="quimb.DMRG2 + CuPy eigsh/eigh",
        krylov=32,
        local_cycles=4,
        peer_dense_limit=128,
        cutoff=1e-12,
        tolerance=1e-10,
    )
    steps = dict(task="dmrg", count=5, actual_count=5, gpu_updates=950)
    peer = dict(steps, solver="quimb_cuda_cupy", peer_krylov=600, peer_matvecs=19200)
    magic = dict(steps, solver="magicq_cuda")
    rows = [settings, peer, magic, dict(task="dmrg")]
    assert report.gpu_pair(header, rows) == ["quimb_cuda_cupy", "magicq_cuda"]
    for pos, change in [
        (0, {"dtype": "complex128"}),
        (1, {"solver": "quimb_cpu"}),
        (1, {"peer_matvecs": 0}),
        (1, {"gpu_updates": 949}),
        (2, {"actual_count": 4}),
        (2, {"gpu_updates": 949}),
    ]:
        changed = rows.copy()
        changed[pos] = {**rows[pos], **change}
        with pytest.raises(ValueError):
            report.gpu_pair(header, changed)


@pytest.mark.parametrize("dtype", ["float64", "complex128"])
def test_quimb_adapter_against_exact_chain(dtype):
    chain = _script("accuracy_chain")
    adapter = _script("chain_gpu_peer")
    qtn = pytest.importorskip("quimb.tensor")
    sparse = pytest.importorskip("scipy.sparse.linalg")
    module = sys.modules[qtn.DMRG2.__module__]
    original = module.MovingEnvironment
    n = 12
    h = qtn.MPO_ham_heis(n, j=(1.0, 1.0, 0.0), cyclic=False).astype(dtype)
    seed = qtn.MPS_computational_state("01" * (n // 2), dtype=dtype)

    def check(t):
        assert isinstance(t, np.ndarray) and t.dtype == dtype

    tensors, stats = adapter._solve(qtn, np, sparse, h, seed, 16, 3, 1e-12, 1e-10, 32, check)
    assert module.MovingEnvironment is original
    assert stats["dense"] + stats["iterative"] == 2 * (n - 1) * 3
    assert min(stats.values()) > 0
    rho = chain.pairs(np, tensors)
    exact = chain.exact_pairs(np, n)
    assert np.abs(np.linalg.eigvalsh(rho - exact)).sum(axis=1).max() / 2 < 1e-4
    assert abs((rho - exact)[:, 1, 2].sum()) / n < 1e-7
