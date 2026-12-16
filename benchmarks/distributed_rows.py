"""Transport-independent validation of one CUDA transform split over separate hosts."""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import subprocess
import time

import numpy as np
import magicq as mq
from magicq import multi_gpu as mg


def state(n):
    # Integer RNG and exact binary scaling give identical input bytes on all hosts.
    phase = np.array([1, -1, 1j, -1j], np.complex128)
    return phase[np.random.default_rng(7261).integers(4, size=1 << n)] / (1 << (n // 2))


def worker(rank, count, n, repeat):
    import cupy as cp

    device = cp.cuda.Device()
    # Only the hash leaves the worker. Refuse ambiguous physical device identities.
    raw = subprocess.check_output(
        ["nvidia-smi", "-i", device.pci_bus_id, "--query-gpu=uuid", "--format=csv,noheader"],
        text=True,
    ).strip()
    if not raw.startswith("GPU-") or len(raw.splitlines()) != 1:
        raise RuntimeError("Could not identify a physical GPU")
    info = cp.cuda.runtime.getDeviceProperties(device.id)
    x = state(n)
    mg.moment_shard(x, rank, count)
    start = time.time()
    times = []
    for _ in range(repeat):
        t = time.perf_counter()
        shard = mg.moment_shard(x, rank, count)
        times.append(time.perf_counter() - t)
    end = time.time()
    record = dict(
        magicq=mq.__version__,
        gpu=info["name"].decode(),
        device_id=hashlib.sha256(raw.encode()).hexdigest(),
        runtime=cp.cuda.runtime.runtimeGetVersion(),
        rank=rank,
        workers=count,
        qubits=n,
        start=start,
        end=end,
        seconds=times,
        shard=asdict(shard),
    )
    if rank == 0:
        t = time.perf_counter()
        m = mg.moments(x, devices=[device.id])
        record["full_seconds"] = time.perf_counter() - t
        record["full"] = {k: np.asarray(v).tolist() for k, v in vars(m).items()}
    return record


def combine(records):
    records = sorted(records, key=lambda r: r["rank"])
    count = len(records)
    if count < 2 or any(
        (r["rank"], r["workers"], r["qubits"]) != (i, count, records[0]["qubits"])
        for i, r in enumerate(records)
    ):
        raise ValueError("Missing or inconsistent workers")
    if len({r["device_id"] for r in records}) != count:
        raise ValueError("Duplicate hardware identity")
    n = records[0]["qubits"]
    if not isinstance(n, int) or n % 2 or not 2 <= n <= 22:
        raise ValueError("Invalid experiment size")
    x = state(n)
    digest = hashlib.sha256(repr(x.shape).encode("ascii"))
    digest.update(memoryview(x).cast("B"))
    for rank, r in enumerate(records):
        shard = r["shard"]
        if (
            r["magicq"] != records[0]["magicq"]
            or shard["dimension"] != x.size
            or shard["start"] != rank * x.size // count
            or shard["stop"] != (rank + 1) * x.size // count
            or shard["input_sha256"] != digest.hexdigest()
        ):
            raise ValueError("Shard does not match experiment metadata")
    m = mg.merge_shards([mg.MomentShard(**r["shard"]) for r in records])
    errors = {
        k: float(np.max(np.abs(v - np.asarray(records[0]["full"][k])))) for k, v in vars(m).items()
    }
    if not all(np.isfinite(e) and e < 1e-10 for e in errors.values()):
        raise ValueError("Mismatch against independent full run")
    overlap = min(r["end"] for r in records) - max(r["start"] for r in records)
    return dict(
        gpus=[r["gpu"] for r in records],
        qubits=records[0]["qubits"],
        interval_overlap_s=max(0.0, overlap),
        errors=errors,
        sre2=float(m.sre2),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--rank", type=int)
    mode.add_argument("--merge", nargs="+", type=Path)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--qubits", type=int, default=18)
    p.add_argument("--repeat", type=int, default=5)
    a = p.parse_args()
    if a.merge:
        out = combine([json.loads(f.read_text()) for f in a.merge])
    else:
        if (
            a.qubits % 2
            or not 2 <= a.qubits <= 22
            or not 0 <= a.rank < a.workers <= 1 << a.qubits
            or a.repeat < 1
        ):
            p.error("Use even qubit count 2..22 and valid worker rank and repeat count.")
        out = worker(a.rank, a.workers, a.qubits, a.repeat)
    print(json.dumps(out, allow_nan=False))


if __name__ == "__main__":
    main()
