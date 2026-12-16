"""Constrain incremental CuPy allocations for a large two-site action.

The budget does not include resident inputs, validation, driver or BLAS state.
"""

import argparse
import json
import statistics
import time

import cupy as cp

from magicq import gpu_sweeps as gs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bond", type=int, default=2048)
    p.add_argument("--mib", type=int, default=384)
    p.add_argument("--repeat", type=int, default=3)
    args = p.parse_args()
    if args.bond < 1 or args.mib < 1 or args.repeat < 1:
        p.error("Provide positive limits")
    if cp.cuda.runtime.is_hip:
        p.error("This budget test targets the CUDA implementation.")

    d = 2 * args.bond
    rng = cp.random.RandomState(1703)
    left, right = (rng.standard_normal((5, d, d)) for _ in range(2))
    x = rng.standard_normal((d, d))
    u, v = (rng.standard_normal((d, 16)) for _ in range(2))
    # Test 256 bilinear forms with a different contraction order outside
    # the measured allocator. No matrix with shape (channels,d,d) is built.
    ref = sum(((u.T @ l) @ x) @ (r.T @ v) for l, r in zip(left, right))

    def run(label, action):
        pool = cp.cuda.MemoryPool()
        pool.set_limit(size=args.mib * 2**20)
        stream = cp.cuda.get_current_stream()
        peak = 0

        def allocate(size):
            nonlocal peak
            ptr = pool.malloc(size)
            peak = max(peak, pool.used_bytes())
            return ptr

        seconds = []
        errors = []
        for i in range(args.repeat + 1):
            stream.synchronize()
            start = time.perf_counter()
            try:
                with cp.cuda.using_allocator(allocate):
                    result = action()
                    stream.synchronize()
            except cp.cuda.memory.OutOfMemoryError:
                if i or label == "magicq":
                    raise
                return {"status": "budget_exceeded"}
            elapsed = time.perf_counter() - start
            err = cp.linalg.norm(u.T @ result @ v - ref) / cp.linalg.norm(ref)
            errors.append(float(err))
            if not errors[-1] < 1e-10:
                raise ArithmeticError("Random projection check failed")
            del result
            if i:
                seconds.append(elapsed)
        return dict(
            status="passed",
            peak_bytes=peak,
            seconds=seconds,
            median_seconds=statistics.median(seconds),
            projection_errors=errors,
        )

    op = gs._Local(cp, left, right, True)
    if not op.stream:
        p.error("Select a larger bond to exercise streaming")
    records = {
        "previous": run("previous", lambda: ((left @ x) @ right.transpose(0, 2, 1)).sum(axis=0)),
        "magicq": run("magicq", lambda: op.action(x.ravel()).reshape(d, d)),
    }
    print(
        json.dumps(
            dict(
                **vars(args),
                channels=5,
                dtype="float64",
                input_bytes=left.nbytes + right.nbytes + x.nbytes,
                device=cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["name"].decode(),
                runtime=cp.cuda.runtime.runtimeGetVersion(),
                cupy=cp.__version__,
                **records,
            ),
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
