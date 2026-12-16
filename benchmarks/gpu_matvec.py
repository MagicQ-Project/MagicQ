"""Compare projected Hamiltonian contractions including the initial packing cost."""

import argparse
import importlib
import json
import statistics
from time import perf_counter
import numpy as np


class Batched:
    def __init__(self, xp, left, right):
        self.left = left
        self.right_t = right.transpose(0, 2, 1)
        self.shape = left.shape[1], right.shape[1]

    def action(self, v):
        return ((self.left @ v.reshape(self.shape)) @ self.right_t).sum(axis=0).reshape(-1)


class Flat(Batched):
    def __init__(self, xp, left, right):
        super().__init__(xp, left, right)
        a, b = self.shape
        self.fleft = xp.ascontiguousarray(left.transpose(1, 0, 2)).reshape(-1, a)
        self.fright = xp.ascontiguousarray(self.right_t).reshape(-1, b)

    def action(self, v):
        a, b = self.shape
        return ((self.fleft @ v.reshape(a, b)).reshape(a, -1) @ self.fright).reshape(-1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--backend", choices=["numpy", "cuda"], default="cuda")
    p.add_argument("--repeat", type=int, default=5)
    p.add_argument("--iters", type=int, default=40)
    args = p.parse_args()
    xp = np if args.backend == "numpy" else importlib.import_module("cupy")

    def sync():
        if xp is not np:
            xp.cuda.get_current_stream().synchronize()

    def host(v):
        return v if xp is np else v.get()

    rng = np.random.default_rng(11)

    def rand(*shape):
        return xp.asarray(rng.standard_normal(shape) + 1j * rng.standard_normal(shape))

    for a, b in [(8, 16), (32, 32), (32, 64), (64, 32), (64, 64), (80, 96), (128, 128), (256, 256)]:
        left, right = rand(5, a, a), rand(5, b, b)
        x = rand(a * b)
        base = Batched(xp, left, right)
        flat = Flat(xp, left, right)
        ref = host(base.action(x))
        z = host(flat.action(x))
        relative_error = np.linalg.norm(z - ref) / np.linalg.norm(ref)
        if relative_error > 1e-12:
            raise ArithmeticError(relative_error)
        timings = {"native": [], "flat": []}
        count = max(2, min(args.iters, round(1e8 / (a * b * (a + b))))) if xp is np else args.iters
        for r in range(args.repeat + 1):
            for name, cls in [("native", Batched), ("flat", Flat)][:: 1 if r % 2 else -1]:
                sync()
                start = perf_counter()
                obj = cls(xp, left, right)
                for _ in range(count):
                    obj.action(x)
                sync()
                elapsed = (perf_counter() - start) * 1e6 / count
                if r:
                    timings[name].append(elapsed)
        out = {key: statistics.median(times) for key, times in timings.items()}
        print(
            json.dumps(
                dict(
                    a=a,
                    b=b,
                    g=5,
                    backend=args.backend,
                    niter=count,
                    relative_error=relative_error,
                    median_microseconds=out,
                    gain=out["native"] / out["flat"],
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
