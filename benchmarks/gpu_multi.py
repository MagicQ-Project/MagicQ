"""Strong scaling including host transfers, raw-bin reduction and synchronization."""

import argparse
import json
from statistics import median
from time import perf_counter

import cupy as cp
import numpy as np

import magicq
from magicq import gpu, multi_gpu as mg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qubits", nargs="+", type=int, default=[13, 16])
    parser.add_argument("--mixed", nargs="+", type=int, default=[10, 12])
    parser.add_argument("--require", type=int, default=1, help="minimum physical device count")
    parser.add_argument("--repeat", type=int, default=5)
    args = parser.parse_args()
    count = cp.cuda.runtime.getDeviceCount()
    if count < max(1, args.require) or args.repeat < 1:
        parser.error("Too few visible CUDA devices or invalid repetition count.")
    ids = list(range(count))
    names = [cp.cuda.runtime.getDeviceProperties(i)["name"].decode() for i in ids]
    print(
        json.dumps(
            dict(
                devices=names,
                magicq=magicq.__version__,
                cupy=cp.__version__,
                runtime=cp.cuda.runtime.runtimeGetVersion(),
                seed=723,
                repeat=args.repeat,
            )
        )
    )
    rng = np.random.default_rng(723)

    def case(a, kind):
        d = a.shape[-1]
        mixed = kind == "density"
        batch = kind is not None
        reference = gpu.moments(cp.asarray(a), validate=False, kind=kind)
        expected = {k: v.get() for k, v in vars(reference).items()}
        budget = 128 << 20
        if not batch:
            # An additional regression even if only one card is available.
            v = cp.asarray(a)
            chunks = [
                gpu._compute(v, None, False, budget, False, row_range=span).get()
                for span in mg._parts(d, 3)
            ]
            merged = mg._merge(chunks, d)
            for key, val in vars(merged).items():
                np.testing.assert_allclose(val, expected[key], atol=1e-11, rtol=1e-11)
            del v
        baseline = None
        for k in range(1, min(count, len(a)) + 1):

            def measure():
                kw = dict(validate=False, devices=ids[:k], workspace_bytes=budget)
                if batch:
                    return mg.batch_moments(a, kind=kind, **kw)
                return mg.moments(a, **kw)

            measure()
            elapsed = []
            worst = 0.0
            for _ in range(args.repeat):
                start = perf_counter()
                out = measure()
                elapsed.append(1000 * (perf_counter() - start))
                for name, val in vars(out).items():
                    err = float(np.max(np.abs(val - expected[name])))
                    worst = max(worst, err)
                    if not np.isfinite(err) or err > 1e-10:
                        raise ArithmeticError((name, err))
            t = median(elapsed)
            if baseline is None:
                baseline = t
            if not batch:
                np.testing.assert_allclose(
                    mg.fourth_moment(a, devices=ids[:k], validate=False),
                    out.fourth_moment,
                    atol=1e-13,
                    rtol=1e-10,
                )
            print(
                json.dumps(
                    dict(
                        qubits=d.bit_length() - 1,
                        batch=len(a) if batch else 1,
                        density=mixed or (not batch and a.ndim == 2),
                        cards=k,
                        max_error=worst,
                        wall_ms=elapsed,
                        median_ms=t,
                        speedup=baseline / t,
                        efficiency=baseline / t / k,
                    )
                ),
                flush=True,
            )

    for n in args.qubits:
        v = rng.normal(size=2**n) + 1j * rng.normal(size=2**n)
        case(v / np.linalg.norm(v), None)
    for n in args.mixed:
        d = 2**n
        z = rng.normal(size=(d, 4)) + 1j * rng.normal(size=(d, 4))
        z /= np.linalg.norm(z)
        case(z @ z.conj().T, None)
    v = rng.normal(size=(65, 2048)) + 1j * rng.normal(size=(65, 2048))
    case(v / np.linalg.norm(v, axis=1, keepdims=True), "state")
    w = v[:, :256]
    w = w / np.linalg.norm(w, axis=1, keepdims=True)
    case(w[:, :, None] * w[:, None, :].conj(), "density")


if __name__ == "__main__":
    main()
