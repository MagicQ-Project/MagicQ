"""Two-site DMRG and post-quench TDVP versus the native C++ CPU implementation."""

import argparse
import json
from statistics import median
from time import perf_counter

import numpy as np

import magicq as mq
from magicq import gpu_sweeps as gs


def overlap(a, b):
    """Contract mixed transfer matrices without expanding the 2**n vector."""
    env = np.ones((1, 1), dtype=np.complex128)
    for x, y in zip(a.tensors(), b.tensors()):
        env = sum(x[:, i, :].conj().T @ env @ y[:, i, :] for i in (0, 1))
    return env.item()


def emit(**row):
    print(json.dumps(row, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sites", type=int, default=24)
    parser.add_argument("--bond", type=int, default=32)
    parser.add_argument("--sweeps", type=int, default=4)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--backend", choices=["cuda", "numpy", "rocm"], default="cuda")
    parser.add_argument(
        "--no-fusion",
        action="store_true",
        help="Use library operations for CUDA reorthogonalization",
    )
    args = parser.parse_args()
    n, chi = args.sites, args.bond
    if n < 4 or n % 2 or min(chi, args.sweeps, args.steps, args.repeat) < 1:
        parser.error("Use even sites >= 4 and positive limits.")
    info = {}
    if args.backend != "numpy":
        import cupy as cp

        info = dict(
            cupy=cp.__version__,
            runtime=cp.cuda.runtime.runtimeGetVersion(),
            device=cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["name"].decode(),
        )
    dt, cutoff, tol, k = 0.05, 1e-12, 1e-10, 32
    emit(
        **vars(args),
        dt=dt,
        tolerance=tol,
        cutoff=cutoff,
        krylov_dimension=k,
        dtype="complex128",
        delta_initial=1.0,
        delta_final=0.5,
        **info,
    )
    h0 = mq.OperatorMPO.xxz(n)
    h1 = mq.OperatorMPO.xxz(n, 0.5)
    x = mq.MPS.product("01" * (n // 2))
    t = mq.Truncation(chi, cutoff)
    dopt = mq.DmrgOptions(args.sweeps, k, tol, t, initial_jitter=0)
    topt = mq.TdvpOptions(k, tol, t)
    opts = dict(
        max_bond=chi,
        cutoff=cutoff,
        krylov_dimension=k,
        tolerance=tol,
        backend=args.backend,
        cuda_fusion=not args.no_fusion,
    )
    ground = None
    for method in ("dmrg", "tdvp"):
        times = {"cpp": [], "sweeps": []}
        for rep in range(args.repeat + 1):
            results = {}
            for engine in ("cpp", "sweeps") if rep % 2 == 0 else ("sweeps", "cpp"):
                begin = perf_counter()
                if method == "dmrg":
                    result = (
                        mq.dmrg(h0, x, dopt)
                        if engine == "cpp"
                        else gs.dmrg(h0, x, sweeps=args.sweeps, initial_jitter=0, **opts)
                    )
                else:
                    result = (
                        mq.tdvp(h1, ground, dt, args.steps, topt)
                        if engine == "cpp"
                        else gs.tdvp(h1, ground, dt, args.steps, **opts)
                    )
                state = result.state
                if engine == "sweeps" and args.backend != "numpy":
                    state = state.to_cpu()
                    cp.cuda.get_current_stream().synchronize()
                seconds = perf_counter() - begin
                if rep:
                    times[engine].append(seconds)
                results[engine] = state
                if method == "dmrg":
                    energy = result.sweep_energies[-1]
                    data = dict(
                        energies=result.sweep_energies,
                        max_residual=result.max_local_residual,
                        loss=result.last_discarded_weight_sum,
                        sweep_converged=result.sweep_converged,
                    )
                else:
                    energy = result.energies[-1]
                    data = dict(energies=result.energies, loss=result.discarded_weight_sum)
                op = h0 if method == "dmrg" else h1
                np.testing.assert_allclose(op.expectation(state), energy, rtol=0, atol=1e-8)
                np.testing.assert_allclose(overlap(state, state), 1, rtol=0, atol=1e-8)
                emit(
                    method=method,
                    engine=engine,
                    rep=rep,
                    warmup=rep == 0,
                    seconds=seconds,
                    largest_output_bond=max(a.shape[-1] for a in state.tensors()),
                    **data,
                )
            a, b = results["cpp"], results["sweeps"]
            if method == "dmrg":
                # Both time evolutions start at the exact same CPU MPS.
                ground = a
            fidelity = abs(overlap(a, b)) ** 2
            spread = abs(op.expectation(a) - op.expectation(b))
            emit(method=method, rep=rep, fidelity=fidelity, energy_difference=spread)
            if not 1 - 1e-6 < fidelity < 1 + 1e-8 or not spread < 1e-6:
                raise ArithmeticError("Results disagree. Check sweep convergence and bond cap.")
        emit(method=method, median_seconds={key: median(v) for key, v in times.items()})


if __name__ == "__main__":
    main()
