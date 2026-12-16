"""Atomic archives, segment boundaries, local order and optional TeNPy comparisons."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from zipfile import ZipFile

import numpy as np
import pytest

import magicq as mq
from magicq.workflows import from_tenpy, load_mps, run_xxz, save_mps


def test_stream_and_mps_roundtrip(tmp_path, rng):
    path = tmp_path / "snapshot.mq"
    chain = mq.MPS.product("1010")
    chain.apply(mq.Circuit(4).h(1).cnot(1, 2).t(2))
    rng.integers(100, size=5)
    save_mps(path, chain, step=7, metadata={"labels": ["α", "β"]}, rng=rng)
    restored = load_mps(path)
    assert restored.version == mq.__version__
    assert restored.step == 7 and restored.metadata == {"labels": ["α", "β"]}
    np.testing.assert_array_equal(rng.integers(100, size=25), restored.rng.integers(100, size=25))
    np.testing.assert_allclose(
        chain.state().amplitudes(), restored.state.state().amplitudes(), atol=1e-12
    )
    with pytest.raises(MemoryError, match="max_bytes"):
        load_mps(path, max_bytes=1)


def test_interrupted_checkpoint_keeps_previous_file(tmp_path, monkeypatch):
    path = tmp_path / "previous"
    state = mq.MPS.product("11")
    save_mps(path, state, step=1)
    before = path.read_bytes()

    def interrupted(*args):
        raise OSError("injected write failure")

    monkeypatch.setattr(os, "replace", interrupted)
    with pytest.raises(OSError, match="injected"):
        save_mps(path, state, step=2)
    assert path.read_bytes() == before
    assert list(tmp_path.iterdir()) == [path]
    assert load_mps(path).step == 1


def test_truncated_and_malformed_archive(tmp_path):
    path = tmp_path / "snap"
    save_mps(path, mq.MPS.product("1"))
    with ZipFile(path) as z:
        meta = json.loads(z.read("metadata.json"))
        tensor = z.read("sites/0")
    path.write_bytes(path.read_bytes()[:-10])
    with pytest.raises(ValueError, match="Corrupt"):
        load_mps(path)
    for changes in (dict(format="magicq.mps/99"), dict(bonds=[2]), dict(step=-1)):
        with ZipFile(path, "w") as z:
            z.writestr("metadata.json", json.dumps({**meta, **changes}))
            z.writestr("sites/0", tensor)
        with pytest.raises(ValueError):
            load_mps(path)
    with ZipFile(path, "w") as z:
        z.writestr("metadata.json", json.dumps(meta))
        z.writestr("sites/0", tensor[:-1])
    with pytest.raises(ValueError, match="size"):
        load_mps(path)


def test_xxz_resume_in_new_process(tmp_path):
    path = tmp_path / "xxz.mq"
    initial = mq.MPS.product("01" * 20)
    truncation = mq.Truncation(20, 1e-12)
    reference = mq.tebd_xxz(initial, 0.04, 7, 1.1, 0.9, truncation)
    run_xxz(
        path,
        initial=initial,
        dt=0.04,
        until=3,
        delta=1.1,
        exchange=0.9,
        truncation=truncation,
        every=2,
    )
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from magicq.workflows import run_xxz; run_xxz(sys.argv[1],until=7,every=2)",
            str(path),
        ],
        check=True,
    )
    restored = run_xxz(path, until=7)
    assert restored.step == 7
    assert restored.metadata["largest_bond"] == reference.largest_bond
    np.testing.assert_allclose(
        restored.metadata["energies"], reference.energies, atol=1e-10, rtol=0
    )
    for segment in ([0, 1], [18, 19, 20, 21], [38, 39]):
        np.testing.assert_allclose(
            restored.state.reduced(segment).elements(),
            reference.state.reduced(segment).elements(),
            atol=1e-10,
            rtol=0,
        )
    with pytest.raises(ValueError, match="Changed"):
        run_xxz(path, dt=0.2, until=9)
    with pytest.raises(ValueError, match="precedes"):
        run_xxz(path, until=1)
    with pytest.raises(FileExistsError):
        run_xxz(path, initial=initial, dt=0.04, until=11)


@pytest.mark.parametrize("conserve", ["Sz", None])
def test_tenpy_physical_labels(conserve):
    pytest.importorskip("tenpy", minversion="1.1")
    from tenpy.networks.mps import MPS
    from tenpy.networks.site import SpinHalfSite

    p = MPS.from_product_state(
        [SpinHalfSite(conserve=conserve)] * 40,
        ["down"] + ["up"] * 39,
        bc="finite",
        unit_cell_width=40,
    )
    q = from_tenpy(p, max_bytes=40 * 32)
    assert q.reduced([0]).probability(1) == pytest.approx(1)
    assert q.reduced([39]).probability(1) == pytest.approx(0)
    assert from_tenpy(p, basis=("down", "up")).reduced([0]).probability(1) == pytest.approx(0)
    with pytest.raises(MemoryError):
        from_tenpy(p, max_bytes=40 * 32 - 1)
    with pytest.raises(ValueError, match="basis"):
        from_tenpy(p, basis=("up", "invalid"))
    p.norm = 2.0
    with pytest.raises(ValueError, match="unit norm"):
        from_tenpy(p)


def test_tenpy_complex_canonical_forms(rng):
    pytest.importorskip("tenpy", minversion="1.1")
    from tenpy.linalg import np_conserved as npc
    from tenpy.networks.mps import MPS
    from tenpy.networks.site import SpinHalfSite

    shape = (2,) * 5
    state = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    state /= np.linalg.norm(state)
    p = MPS.from_full(
        [SpinHalfSite(conserve=None)] * 5,
        npc.Array.from_ndarray_trivial(state, labels=[f"p{i}" for i in range(5)]),
        bc="finite",
        unit_cell_width=5,
    )
    for form in ("A", "B", "C"):
        p.convert_form(form)
        before = p.form.copy()
        np.testing.assert_allclose(
            from_tenpy(p).state().amplitudes(), state.ravel(order="F"), atol=1e-12
        )
        assert p.form == before


def test_workflow_metadata_validation(tmp_path):
    path = tmp_path / "start.mq"
    state = mq.MPS.product("10")
    with pytest.raises(ValueError):
        save_mps(path, state, rng=np.random.Generator(np.random.Philox(2)))
    with pytest.raises(ValueError):
        save_mps(path, state, metadata={"dt": float("nan")})
    assert not path.exists()
    save_mps(path, state, metadata={"method": "tebd_xxz"})
    with pytest.raises(ValueError, match="parameters"):
        run_xxz(path, until=7)
