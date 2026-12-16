"""Benchmark GPU XXZ and noisy layers. Requires CuPy and the MagicQ CPU wheel.

Run with python benchmarks/gpu_evolution.py under a CUDA runtime. The CuPy
array comparator executes the same gates and a vectorized partial-trace
depolarization in place of the CUDA channel. It is an algorithmic baseline,
not a third-party simulator. Timings include dispatch and synchronization.
"""

import json
from pathlib import Path
from time import perf_counter

import numpy as np


def run(n=11, batch=3, depth=3, repeats=10, chain=32, steps=4):
    import cupy as cp
    import magicq as mq

    if "__file__" in globals():
        mq.__path__.insert(0, str(Path(__file__).resolve().parents[1] / "python" / "magicq"))
    from magicq import gpu_evolution as g

    rng = np.random.default_rng(83)
    stream = cp.cuda.get_current_stream()

    def wall(f):
        stream.synchronize()
        begin = perf_counter()
        out = f()
        stream.synchronize()
        return out, (perf_counter() - begin) * 1e3

    # CPU gate sequence has the same truncation order as the GPU implementation.
    bits = ("01" * chain)[:chain]
    cpu = mq.MPS.product(bits)
    step = mq.xxz_step(chain, 0.12, 0.7)
    for _ in range(steps):
        cpu.apply(step, mq.Truncation(64, 1e-12))

    def simulate():
        return g.GpuMPS.product(bits).tebd_xxz(0.12, steps, 0.7)

    simulate()
    gpu, elapsed = wall(simulate)
    err = []
    for keep in ([0, 1, 2], [chain - 1, 0], [chain // 2, chain // 2 - 1]):
        err.append(float(np.max(abs(cpu.reduced(keep).elements() - gpu.reduced(keep).get()))))
    assert max(err) < 1e-9, err

    def scenario(n):
        v = rng.normal(size=2**n) + 1j * rng.normal(size=2**n)
        v /= np.linalg.norm(v)
        layers = [mq.Circuit(n).h(i % n).cnot(n - 1, 0).t(0) for i in range(depth)]
        return v, layers

    psi, small = scenario(5)
    probs = np.array([0.0, 0.137, 1.0])
    curves = g.noisy_layers(psi, small, probs).get()
    for p, out in zip(probs, curves):
        rho = mq.Density.pure(mq.State(psi))
        for layer in small:
            layer.apply(rho)
            for site in range(5):
                rho.depolarize(site, p)
        np.testing.assert_allclose(out, rho.elements(), atol=1e-11, rtol=0)

    psi, layers = scenario(n)
    device = cp.asarray(psi)
    points = np.linspace(0.002, 0.15, batch)
    budget = 16 * batch * 4**n

    def simulate_noise(raw):
        return g._noisy_layers(device, layers, points, True, budget, use_kernel=raw)

    def candidate():
        return simulate_noise(True)

    def reference():
        return simulate_noise(False)

    diff = float(cp.max(cp.abs(candidate() - reference())))
    assert diff < 1e-10, diff
    ms = {"raw_cuda": [], "cupy_array": []}
    methods = [("raw_cuda", candidate), ("cupy_array", reference)]
    for i in range(repeats):
        for name, method in methods[:: (-1 if i % 2 else 1)]:
            ms[name].append(wall(method)[1])
    return {
        "cupy": cp.__version__,
        "dtype": "complex128",
        "n": n,
        "batch": batch,
        "depth": depth,
        "full_noise_ms": ms,
        "noise_max_abs": diff,
        "cupy_over_cuda": float(np.median(ms["cupy_array"]) / np.median(ms["raw_cuda"])),
        "tebd": {
            "sites": chain,
            "steps": steps,
            "max_abs": max(err),
            "largest_bond": gpu.largest_bond,
            "ms": elapsed,
        },
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=11)
    parser.add_argument("--batch", type=int, default=3)
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--chain", type=int, default=32)
    parser.add_argument("--steps", type=int, default=4)
    print(json.dumps(run(**vars(parser.parse_args()))))
