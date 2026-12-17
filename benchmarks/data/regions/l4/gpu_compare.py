"""Time synchronized host-to-host MagicQ SRE2 and save shared input vectors."""

import csv
import hashlib
from pathlib import Path
import time

import cupy as cp
import magicq as mq
import numpy as np
from magicq import gpu

assert mq.__version__ == "0.8.0"
for name in ["gpu.py", "_paired.cu"]:
    print(name, hashlib.sha256((Path(mq.__file__).parent / name).read_bytes()).hexdigest())
print("CUDA", cp.cuda.runtime.runtimeGetVersion(), np.__version__)
with open("gpu-magicq.csv", "w") as f:
    w = csv.writer(f)
    w.writerow(["n", "seed", "repeat", "seconds", "sre2", "pool_reserved"])
    for n in [8, 10, 12, 14, 16, 17, 18]:
        for seed in range(5):
            rng = np.random.default_rng(70000 + 100 * n + seed)
            v = rng.normal(size=2**n) + 1j * rng.normal(size=2**n)
            v /= np.linalg.norm(v)
            v.tofile(f"v-{n}-{seed}.bin")
            for j in range(1 + (3 if n <= 16 else 1)):
                cp.cuda.Stream.null.synchronize()
                t = time.perf_counter()
                value = float(gpu.sre2(cp.asarray(v)))
                cp.cuda.Stream.null.synchronize()
                dt = time.perf_counter() - t
                w.writerow([n, seed, j, dt, value, cp.get_default_memory_pool().total_bytes()])
                f.flush()
        print("MQ", n, value, dt, flush=True)
cp.get_default_memory_pool().free_all_blocks()
