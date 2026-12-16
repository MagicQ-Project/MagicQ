"""Small-system checks for the interacting-chain benchmark."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(scope="module")
def xxz():
    script = Path(__file__).resolve().parents[2] / "benchmarks" / "chain_interacting.py"
    if not script.is_file():
        pytest.skip("Standalone wheel CI omits the benchmark sources")
    spec = spec_from_file_location("xxz", script)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_xxz_observables(xxz):
    singlet = np.array([0, 1, -1, 0]) / np.sqrt(2)
    triplet = np.array([0, 1, 1, 0]) / np.sqrt(2)
    s = np.outer(singlet, singlet)[None, :, :]
    t = np.outer(triplet, triplet)[None, :, :]
    assert xxz.bond_energy(np, s) == pytest.approx(-0.5 - xxz.DELTA / 4)
    assert xxz.bond_energy(np, t) == pytest.approx(0.5 - xxz.DELTA / 4)
    assert xxz.difference(np, s, t) == pytest.approx((0.5, 1.0))


def test_xxz_exact_small_reference(xxz):
    pytest.importorskip("tenpy")
    meta, rho = xxz.solve_reference(np, 8, 32)
    assert meta["actual"] == 16
    assert xxz.dense_check(np, rho) < 1e-12
    # This perturbation leaves the total energy unchanged. The off-diagonal
    # density matrix elements are separately checked by the oracle.
    altered = rho.copy()
    altered[2, 0, 3] += 1e-5
    altered[2, 3, 0] += 1e-5
    assert xxz.bond_energy(np, altered) == xxz.bond_energy(np, rho)
    with pytest.raises(AssertionError):
        xxz.dense_check(np, altered)
