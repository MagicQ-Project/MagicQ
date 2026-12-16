"""Offline tests of the GPU evidence checks. These do not certify any hardware."""

import hashlib
import importlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import magicq as mq


@pytest.fixture
def devices(monkeypatch):
    path = Path(__file__).resolve().parents[2] / "benchmarks"
    if not path.is_dir():
        pytest.skip("Wheel-only test directory excludes benchmark drivers.")
    monkeypatch.syspath_prepend(str(path))
    return importlib.import_module("physical_devices")


def test_device_gate(devices):
    runtime = SimpleNamespace(
        is_hip=True,
        getDeviceCount=lambda: 2,
        runtimeGetVersion=lambda: 6090000,
        getDeviceProperties=lambda i: {"name": b"test"},
    )
    cp = SimpleNamespace(
        __version__="test",
        cuda=SimpleNamespace(
            runtime=runtime, Device=lambda i: SimpleNamespace(pci_bus_id=f"0000:0{i}:00.0")
        ),
    )
    assert [r["device"] for r in devices._devices(cp, "rocm", 2)] == [0, 1]
    with pytest.raises(RuntimeError, match="visible"):
        devices._devices(cp, "rocm", 3)
    with pytest.raises(RuntimeError, match="backend"):
        devices._devices(cp, "cuda", 1)
    cp.cuda.Device = lambda i: SimpleNamespace(pci_bus_id="0000:00:00.0")
    with pytest.raises(RuntimeError, match="Duplicate"):
        devices._devices(cp, "rocm", 2)


@pytest.fixture
def records(devices):
    # Work out the two XOR partitions by explicit two-qubit Pauli expectations.
    x = devices.distributed_rows.state(2)
    digest = hashlib.sha256(repr(x.shape).encode("ascii") + x.tobytes()).hexdigest()
    records = []
    full = mq.moments(x)
    for rank, delta in enumerate([0.5, 1.25]):
        bins = np.zeros((2, 3))
        j = np.arange(4)
        for mask in range(2 * rank, 2 * rank + 2):
            for z in range(4):
                signs = [(-1) ** bin(int(k) & z).count("1") for k in j]
                weight = bin(mask | z).count("1")
                v = abs(np.vdot(x[mask ^ j], x * signs)) ** 2
                bins[:, weight] += [v, v**2]
        records.append(
            dict(
                backend="cuda",
                device_id=str(rank) * 64,
                magicq="test",
                gpu="test",
                scheduled=100,
                duration=1,
                start=100,
                end=101,
                seconds=[1.0],
                stream_ms=[990.0],
                dmrg=dict(
                    delta=delta,
                    energy=np.linalg.eigvalsh(mq.xxz_hamiltonian(8, delta))[0],
                    residual=1e-12,
                    stream_ms=10,
                ),
                rank=rank,
                workers=2,
                qubits=2,
                shard=dict(
                    dimension=4,
                    start=rank * 2,
                    stop=rank * 2 + 2,
                    bins=bins.ravel().tolist(),
                    input_sha256=digest,
                ),
            )
        )
    records[0]["full"] = {
        k: getattr(full, k) for k in devices.multi_gpu.HostMoments.__dataclass_fields__
    }
    return records


def test_distinct_physical_devices_required(devices, records):
    merged = devices.merge(records[::-1])
    assert merged["sre2"] == pytest.approx(records[0]["full"]["sre2"])
    assert merged["interval_overlap_s"] == 1
    records[1]["device_id"] = records[0]["device_id"]
    with pytest.raises(ValueError, match="Duplicate hardware"):
        devices.merge(records)


def test_clock_overlap_required(devices, records):
    records[1].update(start=100.7, end=101.7)
    with pytest.raises(ValueError, match="overlap"):
        devices.merge(records)


@pytest.mark.parametrize(
    "field,value",
    [
        ("backend", "rocm"),
        ("scheduled", 97),
        ("device_id", ""),
        ("seconds", [2]),
        ("stream_ms", [np.nan]),
        ("stream_ms", [0.0]),
        ("stream_ms", [1.0]),
        ("duration", 2),
        ("end", np.inf),
    ],
)
def test_reject_bad_timing_or_metadata(devices, records, field, value):
    records[1][field] = value
    with pytest.raises(ValueError):
        devices.merge(records)


def test_check_energy_and_transform(devices, records):
    reference = records[1]["dmrg"]["energy"]
    records[1]["dmrg"]["energy"] = reference + 1e-4
    with pytest.raises(ValueError, match="DMRG"):
        devices.merge(records)
    records[1]["dmrg"]["energy"] = reference
    records[1]["shard"]["bins"][-1] += 1e-4
    with pytest.raises(ValueError, match="Mismatch"):
        devices.merge(records)
