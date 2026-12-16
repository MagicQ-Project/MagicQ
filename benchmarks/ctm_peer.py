"""YASTN dense CTMRG and full update on the same site tensors as MagicQ."""

import sys
import time

import numpy as np
import yastn
import yastn.tn.fpeps as fp

rows, cols, d, chi, iterations, reps = map(int, sys.argv[1:7])
data = np.fromfile(sys.argv[7], dtype="<c16").reshape(rows, cols, d, d, d, d, 2)
geometry = fp.SquareLattice(dims=(rows, cols), boundary="infinite")
ops = yastn.operators.Spin12(sym="dense", default_dtype="complex128")
z_op = ops.z()
gate = fp.gates.gate_nn_Heisenberg(
    1.0, 0.1j, ops.I(), ops.sz(), ops.sp(), ops.sm(), bond=((0, 0), (0, 1))
)
print("rows,cols,d,chi,iterations,rep,z,seconds,error,solve_gate_seconds,gate_seconds")
for rep in range(reps + 1):
    tensors = {}
    for ij in np.ndindex(rows, cols):
        a = yastn.Tensor(config=ops.config, s=(-1, -1, 1, 1, 1))
        a.set_block(ts=(), Ds=data[ij].shape, val=data[ij].copy())
        tensors[ij] = a
    psi = fp.Peps(geometry=geometry, tensors=tensors)
    start = time.perf_counter()
    env = fp.EnvCTM(psi, init="eye")
    for _ in range(iterations):
        env.update_(opts_svd={"D_total": chi})
    z = env.measure_1site(z_op, site=(0, 0))
    elapsed = time.perf_counter() - start
    # Match MagicQ's second cold environment solve, followed by a single gate.
    full_start = time.perf_counter()
    env = fp.EnvCTM(psi, init="eye")
    for _ in range(iterations):
        env.update_(opts_svd={"D_total": chi})
    start = time.perf_counter()
    info = fp.evolution_step_(
        env,
        [gate],
        opts_svd={"D_total": d},
        max_iter=8,
        opts_post_truncation={"opts_svd": {"D_total": chi}},
        initialization="SVD",
        pinv_cutoffs=(1e-12,),
    )
    stop = time.perf_counter()
    gate_seconds = stop - start
    print(
        rows,
        cols,
        d,
        chi,
        iterations,
        rep,
        z.real,
        elapsed,
        info[0].truncation_error,
        stop - full_start,
        gate_seconds,
        sep=",",
        flush=True,
    )
