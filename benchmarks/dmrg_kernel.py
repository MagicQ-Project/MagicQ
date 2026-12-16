"""Compare local two-site Hamiltonian actions at fixed dtype and tensor shape.

The two-site center has shape (2 * bond, 2 * bond). Peak incremental
allocations include local packing, intermediates and output. Input arrays,
BLAS workspaces outside the array allocator and the Krylov basis are excluded.
"""

import argparse
import json
import statistics
import time
import tracemalloc

import numpy as np

from magicq import gpu_sweeps as gs


class Previous:
    """Contraction and small-matrix dispatch from revision 2abe9ee."""

    def __init__(self, xp, left, right):
        self.left = left
        self.right_t = right.transpose(0, 2, 1)
        self.shape = a, b = left.shape[1], right.shape[1]
        self.packed = 32 < a * b <= 2048 and max(a, b) <= 64
        if self.packed:
            self.packed_left = xp.ascontiguousarray(left.transpose(1, 0, 2)).reshape(-1, a)
            self.packed_right = xp.ascontiguousarray(self.right_t).reshape(-1, b)

    def action(self, v):
        if self.packed:
            tmp = self.packed_left @ v.reshape(self.shape)
            return (tmp.reshape(self.shape[0], -1) @ self.packed_right).reshape(-1)
        return ((self.left @ v.reshape(self.shape)) @ self.right_t).sum(axis=0).reshape(-1)


def measure_peak(xp, action):
    if xp is np:
        tracemalloc.start()
        try:
            result = action()
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        return result, peak

    # A dedicated pool makes each measurement independent of cached blocks
    # from earlier calls. The timed trials use the normal allocator.
    pool = xp.cuda.MemoryPool()
    peak = 0

    def allocate(size):
        nonlocal peak
        ptr = pool.malloc(size)
        peak = max(peak, pool.used_bytes())
        return ptr

    with xp.cuda.using_allocator(allocate):
        result = action()
        xp.cuda.get_current_stream().synchronize()
    if peak < result.nbytes:
        raise RuntimeError("The device allocator did not observe the output.")
    # A CuPy pooled allocation can outlive the pool object without keeping
    # its underlying block alive. Retain only a synchronized external copy.
    owned = result.copy()
    xp.cuda.get_current_stream().synchronize()
    return owned, peak


def benchmark(args, dtype):
    xp = gs._backend(args.backend)
    rng = np.random.default_rng(127)
    d = 2 * args.bond

    def random(shape):
        values = np.empty(shape, dtype=dtype)
        rng.standard_normal(values.view(np.float64).shape, out=values.view(np.float64))
        return xp.asarray(values)

    def sync():
        if xp is not np:
            xp.cuda.get_current_stream().synchronize()

    left, right = (random((args.channels, d, d)) for _ in range(2))
    x = random((d * d,))
    factories = {
        "previous": lambda: Previous(xp, left, right),
        "current": lambda: gs._Local(xp, left, right, False),
    }
    info = {}
    if args.quimb:
        import quimb
        from quimb.tensor.contraction import array_contract

        info["quimb_version"] = quimb.__version__

        class Peer:
            def action(self, v):
                y = array_contract(
                    (left, v.reshape(d, d), right),
                    (("g", "i", "j"), ("j", "k"), ("g", "l", "k")),
                    ("i", "l"),
                    optimize=((0, 1), (0, 1)),
                    backend="numpy" if xp is np else "cupy",
                )
                return y.reshape(-1)

        factories["quimb"] = Peer
    op = factories["current"]()
    path = "packed" if op.packed else "streamed" if op.stream else "batched"
    del op
    peaks = {}
    outputs = {}
    for name, factory in factories.items():
        outputs[name], peaks[name] = measure_peak(xp, lambda: factory().action(x))
    relative_error = float(
        xp.linalg.norm(outputs["current"] - outputs["previous"])
        / xp.linalg.norm(outputs["previous"])
    )
    if args.quimb:
        peer_error = float(
            xp.linalg.norm(outputs["current"] - outputs["quimb"]) / xp.linalg.norm(outputs["quimb"])
        )
        if not peer_error < 1e-11:
            raise ArithmeticError(f"Peer action relative error {peer_error}")
        info["peer_error"] = peer_error
    del outputs
    if not relative_error < 1e-11:
        raise ArithmeticError(f"Local action relative error {relative_error}")
    times = {name: [] for name in factories}
    for rep in range(args.repeat + 1):
        methods = list(factories)
        start_at = rep % len(methods)
        for name in methods[start_at:] + methods[:start_at]:
            sync()
            start = time.perf_counter()
            op = factories[name]()
            for _ in range(args.iters):
                op.action(x)
            sync()
            dt = (time.perf_counter() - start) / args.iters
            del op
            if rep:
                times[name].append(dt)
    medians = {k: statistics.median(v) for k, v in times.items()}
    if xp is not np:
        props = xp.cuda.runtime.getDeviceProperties(xp.cuda.Device().id)
        info.update(device=str(props["name"]), runtime=xp.cuda.runtime.runtimeGetVersion())
    print(
        json.dumps(
            dict(
                **vars(args),
                **info,
                array_version=xp.__version__,
                scalar_type=np.dtype(dtype).name,
                current_path=path,
                relative_error=relative_error,
                peak_incremental_bytes=peaks,
                peak_measurement="tracemalloc" if xp is np else "CuPy pool live bytes",
                seconds_per_action=times,
                median_seconds=medians,
                previous_over_current=medians["previous"] / medians["current"],
            ),
            allow_nan=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["numpy", "cuda", "rocm"], default="cuda")
    parser.add_argument("--quimb", action="store_true")
    parser.add_argument("--bond", type=int, default=1024)
    parser.add_argument("--channels", type=int, default=5)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--iters", type=int, default=3)
    parser.add_argument("--dtype", choices=["both", "float64", "complex128"], default="both")
    args = parser.parse_args()
    if min(args.bond, args.channels, args.repeat, args.iters) < 1:
        parser.error("All dimensions and repeat counts must be positive.")
    for scalar_type in ("float64", "complex128") if args.dtype == "both" else (args.dtype,):
        benchmark(args, scalar_type)
