"""Compare factored, projected and quimb two-site actions on one Pauli-sum MPO."""

import argparse
import json
from statistics import median
from time import perf_counter

import numpy as np

import magicq as mq
from magicq import gpu_sweeps as gs
from magicq._pair import PairAction, compile_pair

if __package__:
    from .dmrg_kernel import measure_peak
else:
    from dmrg_kernel import measure_peak


def coefficients(channels, dtype):
    # Distinct full Pauli strings even where the operator at the center repeats.
    words = "XX YY ZZ XZ ZX XI IX ZI IZ XX YY ZZ".split()[:channels]
    terms = [(1.0, "IXZ"[g // 5] + w + "IZX"[g % 3]) for g, w in enumerate(words)]
    weights = mq.OperatorMPO.pauli_sum(terms).tensors()
    if dtype == "float64":
        weights = gs._real_gauge(weights)
        if weights is None:
            raise RuntimeError("Expected a real gauge for the paired Y operators")
    # Same ordering of physical indices as the sweep.
    a, b = (w.reshape(channels, 2, 2, channels) for w in weights[1:3])
    wl = a.transpose(3, 2, 1, 0).reshape(-1, channels)
    wr = b.transpose(0, 2, 1, 3).reshape(-1, channels)
    # Each channel propagates a single Pauli word. Give quimb the unprojected
    # physical operator, retaining both spins as one four-dimensional leg.
    p = np.arange(channels)
    lhs, rhs = (w.reshape(channels, 2, 2, channels)[p, :, :, p] for w in (wl, wr))
    ops = np.einsum("gij,gkl->gikjl", lhs, rhs).reshape(channels, 4, 4)
    return words, wl, wr, ops


def benchmark(args, dtype):
    import quimb
    from quimb.tensor.contraction import array_contract

    xp = gs._backend(args.backend)
    rng = np.random.default_rng(842)
    d, n = args.bond, args.channels
    words, wl, wr, ops = coefficients(n, dtype)

    def random(shape):
        a = np.empty(shape, dtype=dtype)
        rng.standard_normal(a.view(np.float64).shape, out=a.view(np.float64))
        return a

    def environment():
        # The benchmark exercises a local action, not a variational state.
        a = random((n, d, d))
        return xp.asarray((a + a.conj().transpose(0, 2, 1)) / np.sqrt(2 * d))

    left, right = environment(), environment()
    x = xp.asarray(random((4 * d * d,)))
    left_mpo, right_mpo = xp.asarray(wl), xp.asarray(wr)

    def factored():
        plan = compile_pair(wl, wr)
        if plan is None or plan.dense or plan.runs or len(plan.terms) != n:
            raise RuntimeError("Expected one non-identity term on every channel")
        return PairAction(xp, plan, left, right, None, None)

    def projected():
        lhs = gs._project(left, left_mpo, True)
        rhs = gs._project(right, right_mpo, False)
        return gs._Local(xp, lhs, rhs, False).action

    def peer():
        # The path contracts virtual legs before a small physical transform.
        # Keep the shared index g until the final reduction.
        gate = xp.asarray(ops)

        def action(v):
            result = array_contract(
                (left, v.reshape(d, 4, d), right, gate),
                (("g", "a", "i"), ("i", "p", "j"), ("g", "b", "j"), ("g", "s", "p")),
                ("a", "s", "b"),
                optimize=((0, 1), (0, 2), (0, 1)),
                backend="numpy" if xp is np else "cupy",
            )
            return result.reshape(-1)

        return action

    methods = {"factored": factored, "projected": projected, "quimb": peer}

    def sync():
        if xp is not np:
            xp.cuda.get_current_stream().synchronize()

    def trial(name):
        action = methods[name]()
        for _ in range(args.iters - 1):
            action(x)
        return action(x)

    peaks, errors = {}, {}
    ref, peaks["projected"] = measure_peak(xp, lambda: trial("projected"))
    for key in ("factored", "quimb"):
        result, peaks[key] = measure_peak(xp, lambda: trial(key))
        if result.dtype != ref.dtype or ref.dtype != np.dtype(dtype) or result.shape != ref.shape:
            raise ArithmeticError("Dtype or shape mismatch")
        error = float(xp.linalg.norm(result - ref) / xp.linalg.norm(ref))
        if not error < 1e-11:
            raise ArithmeticError(f"{key} action relative error {error}")
        errors[key] = error
        del result
    del ref

    order = list(methods)
    times = {key: [] for key in order}
    for rep in range(args.repeat + 1):
        for key in order:
            sync()
            start = perf_counter()
            output = trial(key)
            sync()
            elapsed = perf_counter() - start
            if rep:
                times[key].append(elapsed / args.iters)
            del output
        order = order[1:] + order[:1]
    medians = {k: median(v) for k, v in times.items()}
    info = dict(device="cpu", peak_measurement="tracemalloc")
    if xp is not np:
        runtime = xp.cuda.runtime
        props = runtime.getDeviceProperties(runtime.getDevice())
        info.update(
            device=props["name"].decode(),
            runtime=runtime.runtimeGetVersion(),
            peak_measurement="CuPy pool live bytes",
        )
    print(
        json.dumps(
            dict(
                **vars(args),
                **info,
                magicq=mq.__version__,
                quimb_version=quimb.__version__,
                array_version=xp.__version__,
                scalar_type=dtype,
                center_words=words,
                relative_error=errors,
                peak_incremental_bytes=peaks,
                seconds_per_action=times,
                median_seconds=medians,
                projected_over_factored=medians["projected"] / medians["factored"],
                quimb_over_factored=medians["quimb"] / medians["factored"],
            ),
            allow_nan=False,
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["numpy", "cuda", "rocm"], default="cuda")
    parser.add_argument("--bond", type=int, default=1024)
    parser.add_argument("--channels", type=int, choices=[5, 12], default=5)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--iters", type=int, default=3)
    parser.add_argument("--dtype", choices=["both", "float64", "complex128"], default="both")
    args = parser.parse_args()
    if min(args.bond, args.repeat, args.iters) < 1:
        parser.error("Use a positive bond, repeat count and action count.")
    for dtype in ("float64", "complex128") if args.dtype == "both" else (args.dtype,):
        benchmark(args, dtype)


if __name__ == "__main__":
    main()
