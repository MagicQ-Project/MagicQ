"""Independent quimb DMRG2 comparison, alternating directions and matched XXZ inputs."""

import argparse
import json
import os
import statistics
import time


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sites", type=int, default=24)
    p.add_argument("--bond", type=int, default=32)
    p.add_argument("--sweeps", type=int, default=4)
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--dtype", choices=["complex128", "float64"], default="complex128")
    p.add_argument("--backend", choices=["numpy", "cuda", "rocm"], default="cuda")
    p.add_argument(
        "--no-fusion",
        action="store_true",
        help="Use library operations for CUDA reorthogonalization",
    )
    args = p.parse_args()
    if (
        args.sites < 4
        or args.sites % 2
        or min(args.bond, args.sweeps, args.repeat, args.threads) < 1
    ):
        p.error("Use even sites >= 4 and positive limits.")
    return args


def emit(**kw):
    print(json.dumps(kw, allow_nan=False), flush=True)


def main():
    args = parse()
    for key in (
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OMP_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "QUIMB_NUM_THREAD_WORKERS",
        "NUMBA_NUM_THREADS",
    ):
        os.environ[key] = str(args.threads)

    import numpy as np
    import quimb
    import quimb.tensor as qtn
    import magicq as mq
    from magicq import gpu_sweeps

    n, bond, sweeps = args.sites, args.bond, args.sweeps
    cutoff, tol, k = 1e-12, 1e-10, 32
    bits = "01" * (n // 2)
    h = mq.OperatorMPO.xxz(n)
    x = mq.MPS.product(bits)
    qh = qtn.MPO_ham_heis(n, j=(1.0, 1.0, 1.0), cyclic=False).astype(args.dtype)
    qx = qtn.MPS_computational_state(bits, dtype=args.dtype)
    expected = -(n - 1) / 4
    np.testing.assert_allclose(
        [h.expectation(x), qx.H @ qh.apply(qx)], expected, atol=1e-11, rtol=0
    )
    info = {}
    if args.backend != "numpy":
        import cupy as cp

        info = dict(
            cupy=cp.__version__,
            runtime=cp.cuda.runtime.runtimeGetVersion(),
            device=cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["name"].decode(),
        )

    emit(
        **vars(args),
        quimb=quimb.__version__,
        numpy=np.__version__,
        cutoff=cutoff,
        tolerance=tol,
        initial_jitter=0,
        krylov_dimension=k,
        model="open Heisenberg S=1/2, J=1, Neel",
        **info,
    )

    def peer():
        solver = qtn.DMRG2(qh, bond_dims=bond, cutoffs=cutoff, p0=qx)
        solver.opts.update(local_eig_tol=tol, local_eig_ncv=k, bond_compress_cutoff_mode="rsum2")
        # quimb counts passes. Force a matching number of complete round trips.
        solver.solve(sweep_sequence="RL", max_sweeps=2 * sweeps, tol=0)
        return solver

    def magic():
        result = gpu_sweeps.dmrg(
            h,
            x,
            sweeps=sweeps,
            max_bond=bond,
            cutoff=cutoff,
            tolerance=tol,
            krylov_dimension=k,
            initial_jitter=0,
            early_stop=False,
            backend=args.backend,
            cuda_fusion=not args.no_fusion,
            real_if_possible=args.dtype == "float64",
        )
        state = result.state
        if args.backend != "numpy":
            state = state.to_cpu()
            cp.cuda.get_current_stream().synchronize()
        return result, state

    def native():
        options = mq.DmrgOptions(sweeps, k, tol, mq.Truncation(bond, cutoff), initial_jitter=0)
        result = mq.dmrg(h, x, options)
        return result, result.state

    methods = {"quimb_cpu": peer}
    if args.dtype == "complex128":
        methods["magicq_cpp_cpu"] = native
    methods["magicq_" + args.backend] = magic
    samples = {name: [] for name in methods}
    for rep in range(args.repeat + 1):
        energies = {}
        shifts = {}
        for name in list(methods)[:: (-1 if rep % 2 else 1)]:
            start = time.perf_counter()
            result = methods[name]()
            seconds = time.perf_counter() - start
            if name == "quimb_cpu":
                state = result.state
                value = (state.H @ qh.apply(state)) / (state.H @ state)
                history = np.real(result.energies[1::2])
                chi = state.max_bond()
            else:
                result, state = result
                value = h.expectation(state)
                history = result.sweep_energies
                chi = max(a.shape[-1] for a in state.tensors())
            energies[name] = float(value.real)
            shifts[name] = float(abs(history[-1] - history[-2])) if len(history) > 1 else None
            emit(
                method=name,
                rep=rep,
                warmup=rep == 0,
                seconds=seconds,
                energy=energies[name],
                energy_shift=shifts[name],
                actual_sweeps=len(history),
                chi=int(chi),
            )
            if rep:
                samples[name].append(seconds)
            if chi > bond or abs(value.imag) > 1.0e-8 or not np.isfinite(value):
                raise ArithmeticError("Invalid MPS result")
        spread = max(energies.values()) - min(energies.values())
        matched = spread <= 1e-7 and all(v is not None and v < 1e-7 for v in shifts.values())
        emit(rep=rep, spread=spread, matched=matched)
        if not matched:
            raise ArithmeticError("Energies are not converged and matched. Increase sweeps.")
    emit(median_seconds={k: statistics.median(v) for k, v in samples.items()})


if __name__ == "__main__":
    main()
