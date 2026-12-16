"""Open XX ground state and a reversible XXZ quench without dense expansion."""

import argparse
import json
import math
from time import perf_counter

import numpy as np

import magicq as mq
from magicq import gpu_sweeps


def overlap(x, y):
    z = np.ones((1, 1), complex)
    for l, r in zip(x.tensors(), y.tensors()):
        z = sum(l[:, i].conj().T @ z @ r[:, i] for i in range(2))
    return z.item()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sites", type=int, default=64)
    p.add_argument("--bond", type=int, default=96)
    p.add_argument("--steps", type=int, default=3)
    p.add_argument("--sweeps", type=int, default=7)
    p.add_argument("--backend", choices=["numpy", "cuda", "rocm"], default="cuda")
    args = p.parse_args()
    n = args.sites
    if n < 4 or n % 2 or min(args.bond, args.steps, args.sweeps) <= 0:
        p.error("Choose an even chain and positive run limits.")
    opts = dict(max_bond=args.bond, backend=args.backend, tolerance=1e-10, cutoff=1e-12)
    # Jordan-Wigner hopping amplitude J/2. Fill the negative one-particle levels.
    exact = math.fsum(math.cos(math.pi * k / (n + 1)) for k in range(n // 2 + 1, n + 1))
    h = mq.OperatorMPO.xxz(n, 0.0)
    x = mq.MPS.product("01" * (n // 2))
    start = perf_counter()
    result = gpu_sweeps.dmrg(h, x, sweeps=args.sweeps, initial_jitter=0.0, **opts)
    a = result.state if args.backend == "numpy" else result.state.to_cpu()
    energy = h.expectation(a).real
    print(
        json.dumps(
            dict(
                **vars(args),
                magicq=mq.__version__,
                history=result.sweep_energies,
                seconds=perf_counter() - start,
                exact=exact,
                computed=energy,
                converged=result.sweep_converged,
                chi=result.largest_bond,
                error=energy - exact,
                residual=result.max_local_residual,
                discarded=result.last_discarded_weight_sum,
            ),
            allow_nan=False,
        ),
        flush=True,
    )
    # Test a genuinely time-dependent state, not an eigenstate of the second MPO.
    q = mq.OperatorMPO.xxz(n, 0.7)
    initial = result.state
    for dt in (0.05, -0.05):
        start = perf_counter()
        out = gpu_sweeps.tdvp(q, initial, dt, args.steps, **opts)
        b = out.state if args.backend == "numpy" else out.state.to_cpu()
        seconds = perf_counter() - start
        initial = out.state
        norm = abs(overlap(b, b))
        fidelity = abs(overlap(a, b)) ** 2
        drift = max(abs(e - out.energies[0]) for e in out.energies)
        print(
            json.dumps(
                dict(
                    dt=dt,
                    seconds=seconds,
                    norm=norm,
                    fidelity=fidelity,
                    drift=drift,
                    chi=out.largest_bond,
                    energies=out.energies,
                    discarded=out.discarded_weight_sum,
                ),
                allow_nan=False,
            ),
            flush=True,
        )
        if abs(norm - 1) > 1e-8 or drift > 1e-4 or abs(q.expectation(b) - out.energies[-1]) > 1e-8:
            raise ArithmeticError("TDVP normalization or energy check failed")
    if not -1e-9 <= energy - exact <= 1e-4 or abs(fidelity - 1) > 1e-4:
        raise ArithmeticError("Increase the bond dimension or sweep count")


if __name__ == "__main__":
    main()
