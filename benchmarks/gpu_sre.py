"""Host-to-host FP64 comparison. Run before gpu_sre.jl in the same empty directory."""

import argparse
import json
import time
from pathlib import Path

import cupy as cp
import numpy as np

import magicq as mq

mq.__path__.insert(0, str(Path(__file__).resolve().parents[1] / "python" / "magicq"))
from magicq import gpu


def benchmark(n, repeats=10, full=False):
    rng = np.random.default_rng(299 + n)
    v = rng.standard_normal(2**n) + 1j * rng.standard_normal(2**n)
    v /= np.linalg.norm(v)
    v.tofile(f"vector{n}.bin")

    def call():
        buf = cp.asarray(v)
        return float(gpu.moments(buf).sre2 if full else gpu.sre2(buf))

    tic = time.perf_counter()
    result = call()
    first = time.perf_counter() - tic
    times = []
    for _ in range(repeats):
        tic = time.perf_counter()
        value = call()
        times.append((time.perf_counter() - tic) * 1e3)
        assert abs(value - result) < 1e-10
    record = dict(n=n, sre=result, first_s=first, ms=times)
    print(json.dumps(record), flush=True)
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="Accumulate both weight spectra")
    parser.add_argument("--sizes", type=int, nargs="+", default=[10, 12, 14, 16, 18])
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()
    for n in args.sizes:
        benchmark(n, args.repeats, args.full)
