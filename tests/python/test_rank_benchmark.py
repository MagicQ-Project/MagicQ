"""Small independent checks for the full-rank DMRG stress test."""

import json
import runpy
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2] / "benchmarks"
if not ROOT.is_dir():
    pytest.skip("The wheel-only smoke tests omit the benchmark tree", allow_module_level=True)

benchmark = runpy.run_path(str(ROOT / "bond_dmrg.py"))
report = runpy.run_path(str(ROOT / "bond_report.py"))


@pytest.mark.parametrize("real", [True, False])
def test_independent_dense_oracle(rng, real):
    # Compare the balanced contraction to direct summation over all internal
    # indices on four asymmetric, unnormalized sites.
    tensors = [rng.normal(size=shape) for shape in [(1, 2, 2), (2, 2, 3), (3, 2, 4), (4, 2, 1)]]
    if not real:
        tensors = [a + 1j * rng.normal(size=a.shape) for a in tensors]
    vector = np.einsum("aib,bjc,ckd,dle->ijkl", *tensors).ravel()
    np.testing.assert_allclose(benchmark["reconstruct"](tensors, 2), vector, atol=1e-13)
    expected = np.zeros_like(vector)
    for op in (np.array([[0, 1], [1, 0]]), np.diag([1, -1])):
        expected -= np.kron(op, np.kron(np.eye(4), op)) @ vector
        expected -= np.kron(np.eye(2), np.kron(np.kron(op, op), np.eye(2))) @ vector
    np.testing.assert_allclose(benchmark["hamiltonian_action"](vector, 2), expected, atol=1e-13)


def test_center_dimension_alone_is_insufficient():
    _, sites = benchmark["problem"](4, real=True)
    # Pad a rank-8 seed to the expected central dimension without changing its state.
    sites[3] = np.pad(sites[3], ((0, 0), (0, 0), (0, 8)))
    sites[4] = np.pad(sites[4], ((0, 8), (0, 0), (0, 0)))
    initial = benchmark["check"](sites, 4)
    assert initial["final_center_bond"] == 16
    assert initial["min_schmidt_lower_bound"] < 0
    with pytest.raises(ValueError):
        report["validate_state"](initial, 16, -8)


@pytest.mark.parametrize("real", [False, True])
def test_full_sweeps(monkeypatch, capsys, real):
    args = ["benchmark", "--backend", "numpy", "--pairs", "4", "--sweeps", "2"]
    monkeypatch.setattr(sys, "argv", args + (["--real"] if real else []))
    benchmark["main"]()
    header, trial, summary = [json.loads(row) for row in capsys.readouterr().out.splitlines()]
    assert header["initial"]["final_center_bond"] == 8
    assert len(trial["sweep_energies"]) == 2
    report["validate_state"](trial, 16, -8)
    assert trial["min_schmidt_lower_bound"] > 0.24999999
    assert summary["median_after_first"] is None
    report["validate_dmrg"]([header, trial, summary], functional=True)
    with pytest.raises(ValueError, match="profile"):
        report["validate_dmrg"]([header, trial, summary])


def test_gpu_profile_audit(monkeypatch, capsys):
    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount() == 0:
            pytest.skip("No GPU")
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip("GPU driver unavailable")
    backend = "rocm" if cp.cuda.runtime.is_hip else "cuda"
    args = ["benchmark", "--backend", backend, "--pairs", "4", "--real", "--profile"]
    monkeypatch.setattr(sys, "argv", args)
    benchmark["main"]()
    records = [json.loads(row) for row in capsys.readouterr().out.splitlines()]
    report["validate_dmrg"](records, functional=True)
    with pytest.raises(ValueError, match="warmup"):
        report["validate_dmrg"](records)
    splits = records[-2]["split_shapes"]
    assert len(splits) == 14
    assert splits[3] == splits[10] == [16, 16, "float64"]
    splits[10][0] = 8
    with pytest.raises(ValueError, match="center"):
        report["validate_dmrg"](records, functional=True)
