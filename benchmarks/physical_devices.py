"""Check real GPU execution, locally or on two independently scheduled CUDA hosts."""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import re
import subprocess
import threading
import time

import numpy as np

import magicq as mq
from magicq import gpu_sweeps, multi_gpu

if __package__:
    from . import distributed_rows
else:
    import distributed_rows


def _identity(cp, backend, index):
    runtime = cp.cuda.runtime
    if bool(runtime.is_hip) != (backend == "rocm"):
        raise RuntimeError(f"CuPy does not match requested backend {backend}")
    info = runtime.getDeviceProperties(index)
    pci = cp.cuda.Device(index).pci_bus_id
    raw = pci
    if backend == "cuda":
        # Ask for the physical GPU, even if the visible device is a partition.
        raw = subprocess.check_output(
            ["nvidia-smi", "-i", pci, "--query-gpu=uuid", "--format=csv,noheader"], text=True
        ).strip()
        if not re.fullmatch(r"GPU-[A-Fa-f0-9-]{36}", raw):
            raise RuntimeError("No unambiguous physical CUDA UUID")
    if not pci or not raw:
        raise RuntimeError("No physical device identity")
    return dict(
        backend=backend,
        gpu=info["name"].decode(),
        pci=pci,
        device=index,
        device_id=hashlib.sha256(raw.encode()).hexdigest(),
        runtime=runtime.runtimeGetVersion(),
        cupy=cp.__version__,
        magicq=mq.__version__,
    )


def _devices(cp, backend, count):
    if count < 1 or cp.cuda.runtime.getDeviceCount() < count:
        raise RuntimeError(f"Need {count} visible {backend} devices")
    rows = [_identity(cp, backend, i) for i in range(count)]
    if any(len({r[k] for r in rows}) != count for k in ("device_id", "pci")):
        raise RuntimeError("Duplicate physical device")
    return rows


def _dmrg(cp, row, rank):
    """Measure a resident eight-spin XXZ solve against exact diagonalization."""
    device = row["device"]
    if cp.cuda.runtime.getDevice() != device:
        raise RuntimeError("Wrong current device")
    delta = (0.5, 1.25)[rank % 2]
    h = mq.OperatorMPO.xxz(8, delta)
    a, b = cp.cuda.Event(), cp.cuda.Event()
    a.record()
    out = gpu_sweeps.dmrg(
        h,
        mq.MPS.product("01" * 4),
        initial_jitter=0,
        max_bond=16,
        sweeps=4,
        early_stop=False,
        backend=row["backend"],
    )
    b.record()
    b.synchronize()
    elapsed = cp.cuda.get_elapsed_time(a, b)
    tensors = out.state._sites
    if len(tensors) != 8 or any(
        not isinstance(t, cp.ndarray) or t.device.id != device or t.dtype != cp.complex128
        for t in tensors
    ):
        raise RuntimeError("DMRG tensors left the selected GPU")
    matrix = mq.xxz_hamiltonian(8, delta)
    exact = np.linalg.eigvalsh(matrix)[0]
    psi = out.state.to_cpu().state().amplitudes()
    residual = float(np.linalg.norm(matrix @ psi - exact * psi))
    energy = out.sweep_energies[-1]
    if not (
        len(out.sweep_energies) == 4
        and out.largest_bond == 16
        and abs(np.linalg.norm(psi) - 1) < 1e-10
        and residual < 1e-8
        and abs(energy - exact) < 1e-9
        and 0 < elapsed < np.inf
    ):
        raise ArithmeticError("DMRG failed the dense ground-state check")
    return dict(delta=delta, energy=energy, residual=residual, stream_ms=elapsed)


def local(backend, count):
    """Exercise the per-card scheduler, then check the public batch API."""
    import cupy as cp

    rows = _devices(cp, backend, count)
    ids = list(range(count))
    gate = threading.Barrier(count, timeout=60)

    def solve(lo, hi):
        cp.cuda.get_current_stream().synchronize()
        gate.wait()
        return _dmrg(cp, rows[lo], lo)

    results = multi_gpu._run(cp, ids, count, solve)
    jobs = [(mq.OperatorMPO.xxz(8, r["delta"]), mq.MPS.product("01" * 4)) for r in results]
    batch = gpu_sweeps.batch_dmrg(
        jobs,
        backend=backend,
        devices=ids,
        max_bond=16,
        sweeps=4,
        initial_jitter=0,
        early_stop=False,
        real_if_possible=False,
    )
    energies = [h.expectation(r.state).real for (h, _), r in zip(jobs, batch)]
    np.testing.assert_allclose(energies, [r["energy"] for r in results], atol=1e-9, rtol=0)
    report = dict(mode="single_host", devices=rows, dmrg=results, complex_batch=energies)
    if backend == "cuda":
        x = distributed_rows.state(12)
        ref = mq.moments(x)
        actual = multi_gpu.moments(x, devices=ids)
        for name, value in vars(actual).items():
            np.testing.assert_allclose(value, getattr(ref, name), atol=1e-10, rtol=0)
        report["sre2"] = actual.sre2
    return report


def worker(rank, start, seconds, qubits):
    """Run a timed shard on one NVIDIA GPU. Return no raw UUID or host identifier."""
    import cupy as cp

    (row,) = _devices(cp, "cuda", 1)
    with cp.cuda.Device(0):
        row["dmrg"] = _dmrg(cp, row, rank)
        x = distributed_rows.state(qubits)
        multi_gpu.moment_shard(x, rank, 2)
        cp.cuda.get_current_stream().synchronize()
        delay = start - time.time()
        if not 0 <= delay <= 600:
            raise ValueError("Choose a common UTC start after warmup, within ten minutes")
        time.sleep(delay)
        a, b = cp.cuda.Event(), cp.cuda.Event()
        wall, streams = [], []
        begin = time.time()
        origin = time.perf_counter()
        while time.perf_counter() - origin < seconds or not wall:
            t = time.perf_counter()
            a.record()
            shard = multi_gpu.moment_shard(x, rank, 2)
            b.record()
            b.synchronize()
            wall.append(time.perf_counter() - t)
            streams.append(cp.cuda.get_elapsed_time(a, b))
        row.update(
            rank=rank,
            workers=2,
            qubits=qubits,
            scheduled=start,
            duration=seconds,
            start=begin,
            end=time.time(),
            seconds=wall,
            stream_ms=streams,
            shard=asdict(shard),
        )
        if rank == 0:
            reference = multi_gpu.moments(x, devices=[0])
            row["full"] = {k: np.asarray(v).tolist() for k, v in vars(reference).items()}
    return row


def merge(records):
    """Validate identities, clocks and a complete XOR partition on a CPU."""
    if len(records) != 2:
        raise ValueError("Supply two independent GPU records")
    start, duration = records[0]["scheduled"], records[0]["duration"]
    if not (0 < start < np.inf and 1 <= duration <= 300):
        raise ValueError("Invalid schedule")
    for r in records:
        elapsed = r["end"] - r["start"]
        wall, streams = r["seconds"], r["stream_ms"]
        if not (
            r["backend"] == "cuda"
            and re.fullmatch("[0-9a-f]{64}", r["device_id"])
            and r["scheduled"] == start
            and r["duration"] == duration
            and 0 <= r["start"] - start <= 1
            and duration - 0.01 <= elapsed < np.inf
            and len(wall) == len(streams) > 0
            and all(
                0 < dt < np.inf and 0 < event <= 1100 * dt + 1 for dt, event in zip(wall, streams)
            )
            and sum(streams) >= 800 * duration
            and abs(elapsed - sum(wall)) <= 0.1 * elapsed
        ):
            raise ValueError("Invalid device, schedule or timing evidence")
        dmrg = r["dmrg"]
        delta = (0.5, 1.25)[r["rank"] % 2]
        if not (
            dmrg["delta"] == delta
            and 0 <= dmrg["residual"] < 1e-8
            and 0 < dmrg["stream_ms"] < np.inf
            and abs(dmrg["energy"] - np.linalg.eigvalsh(mq.xxz_hamiltonian(8, delta))[0]) < 1e-9
        ):
            raise ValueError("Invalid DMRG result")
    out = distributed_rows.combine(records)
    if not out["interval_overlap_s"] >= duration * 0.8:
        raise ValueError("Insufficient host-clock overlap")
    return dict(mode="two_cuda_hosts", scheduled=start, duration=duration, **out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    here = modes.add_parser("local", help="visible devices on one host")
    here.add_argument("--backend", choices=("cuda", "rocm"), required=True)
    here.add_argument("--devices", type=int, default=1)
    remote = modes.add_parser("worker", help="one rank per independent CUDA host")
    remote.add_argument("--rank", type=int, choices=(0, 1), required=True)
    remote.add_argument("--start", type=int, required=True, help="UTC Unix time in seconds")
    remote.add_argument("--seconds", type=int, default=12)
    remote.add_argument("--qubits", type=int, choices=(16, 18), default=18)
    modes.add_parser("merge").add_argument("files", type=Path, nargs=2)
    args = parser.parse_args()
    if args.mode == "local":
        result = local(args.backend, args.devices)
    elif args.mode == "worker":
        if not 1 <= args.seconds <= 300:
            parser.error("Use a duration from 1 to 300 seconds.")
        result = worker(args.rank, args.start, args.seconds, args.qubits)
    else:
        result = merge([json.loads(f.read_text()) for f in args.files])
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
