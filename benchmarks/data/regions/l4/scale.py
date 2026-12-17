"""Single-call size checks. Run large.jl on the same binary inputs."""

import csv
import time

import cupy as cp
import magicq
import numpy as np
from magicq import gpu

assert magicq.__version__ == "0.8.0"
with open("stress.csv", "w") as f:
    w = csv.writer(f)
    w.writerow(["n", "seed", "seconds", "sre2", "pool_bytes"])
    for n in (19, 20):
        seed = 70000 + 100 * n
        rng = np.random.default_rng(seed)
        v = rng.normal(size=2**n) + 1j * rng.normal(size=2**n)
        v /= np.linalg.norm(v)
        v.tofile(f"v-{n}-0.bin")
        cp.get_default_memory_pool().free_all_blocks()
        cp.cuda.Stream.null.synchronize()
        t = time.perf_counter()
        value = float(gpu.sre2(cp.asarray(v)))
        cp.cuda.Stream.null.synchronize()
        dt = time.perf_counter() - t
        w.writerow([n, seed, dt, value, cp.get_default_memory_pool().total_bytes()])
        f.flush()
        print("SCALE", n, dt, value, flush=True)
cp.get_default_memory_pool().free_all_blocks()
