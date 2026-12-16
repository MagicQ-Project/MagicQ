"""Partition an entangled phase scan across two GPU hosts and audit every sample."""

import argparse
import json
from pathlib import Path
import time

import numpy as np

import magicq


def grid(n, count):
    """A product of equal equatorial qubits followed by a reversible XOR circuit."""
    theta = (np.arange(count) + 0.5) * np.pi / (2 * count)
    f = 1 - np.sin(2 * theta) ** 2 / 4
    entropy = -n * np.log2(f)
    derivative = n * np.sin(4 * theta) / (2 * np.log(2) * f)
    return theta, np.column_stack([entropy, derivative])


def worker(device, rank, n, count, start):
    import torch as t
    from magicq import torch as mt
    from torch_grad import hardware

    dev, sync, chip = hardware(device)
    angles, _ = grid(n, count)
    weight = [bin(i ^ (i >> 1)).count("1") for i in range(1 << n)]
    w = t.tensor(weight, device=dev, dtype=t.float32)

    def sample(i):
        a = t.tensor(float(angles[i]), device=dev, dtype=t.float32, requires_grad=True)
        phase = w * a
        state = t.complex(phase.cos(), phase.sin()) / np.sqrt(1 << n).item()
        y = mt.sre2(state, validate=False)
        (slope,) = t.autograd.grad(y, a)
        if any(x.device.type != dev for x in (state, y, slope)):
            raise ArithmeticError("Device transfer")
        return [y.item(), slope.item()]

    stride = 1 if rank is None else 2
    sample(rank or 0)
    sync()
    if start:
        if time.time() > start:
            raise ValueError("Missed start, choose a later UTC timestamp")
        time.sleep(max(0.0, start - time.time()))
    begin = time.time()
    records = []
    for i in range(rank or 0, count, stride):
        records.append([i, *sample(i), time.time()])
    sync()
    end = time.time()
    idx = np.arange(rank or 0, count, stride)
    errors = np.abs(np.asarray(records)[:, 1:3] - grid(n, count)[1][idx]).max(axis=0)
    if not np.isfinite(errors).all() or (errors > [3e-5, 3e-4]).any():
        raise ArithmeticError(f"Analytic accuracy check failed: {errors}")
    return dict(
        max_errors=errors.tolist(),
        rank=rank,
        device=device,
        chip=chip,
        magicq=magicq.__version__,
        torch=t.__version__,
        qubits=n,
        count=count,
        begin=begin,
        end=end,
        records=records,
    )


def merge(files):
    jobs = sorted([json.loads(f.read_text()) for f in files], key=lambda j: j["rank"])
    first, second = jobs
    n, count = first["qubits"], first["count"]
    _, truth = grid(n, count)
    if {j["device"] for j in jobs} not in ({"mps", "cuda"}, {"mps", "rocm"}, {"cuda", "rocm"}):
        raise ValueError("Need two separate GPU backends")
    lo = max(j["begin"] for j in jobs)
    hi = min(j["end"] for j in jobs)
    errors, active = [], []
    for rank, j in enumerate(jobs):
        if (j["rank"], j["qubits"], j["count"], j["magicq"]) != (rank, n, count, first["magicq"]):
            raise ValueError("Incompatible jobs")
        rows = np.asarray(j["records"])
        np.testing.assert_array_equal(rows[:, 0], np.arange(rank, count, 2))
        if not np.isfinite(rows).all() or not np.all(np.diff(rows[:, 3]) >= 0):
            raise ValueError("Invalid samples")
        if not j["begin"] <= rows[0, 3] <= rows[-1, 3] <= j["end"]:
            raise ValueError("Out-of-window result")
        errors.append(np.abs(rows[:, 1:3] - truth[rank::2]).max(axis=0).tolist())
        active.append(int(((rows[:, 3] > lo) & (rows[:, 3] < hi)).sum()))
    if np.max(errors, axis=0)[0] > 3e-5 or np.max(errors, axis=0)[1] > 3e-4:
        raise ArithmeticError(f"Analytic accuracy check failed: {errors}")
    if hi <= lo or min(active) < 2:
        raise ValueError("No measured overlap")
    return dict(
        qubits=n,
        count=count,
        chips=[j["chip"] for j in jobs],
        max_errors=errors,
        overlap_seconds=hi - lo,
        completions_in_overlap=active,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--device", choices=["mps", "cuda", "rocm"])
    mode.add_argument("--merge", type=Path, nargs=2)
    p.add_argument("--rank", type=int, choices=(0, 1), help="Omit for the full single-device scan")
    p.add_argument("--qubits", type=int, default=10)
    p.add_argument("--count", type=int, default=2048)
    p.add_argument("--start", type=int, help="Shared Unix time in seconds after warmup")
    a = p.parse_args()
    if a.merge:
        result = merge(a.merge)
    else:
        if not 2 <= a.qubits <= 12 or a.count < 8:
            p.error("Choose 2..12 qubits and at least 8 samples.")
        result = worker(a.device, a.rank, a.qubits, a.count, a.start)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
