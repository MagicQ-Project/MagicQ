"""Run the quimb 1.16 DMRG2 sweep with CuPy local eigensolvers.

Stock DMRG2 sends its inner problem to a host solver. This benchmark adapter
uses the same quimb environments, effective operator, SVD and sweep code.
It replaces the local eigensolver and places scalar boundaries on device.
The patch to quimb's boundary class is scoped to the single-process run.
"""

import math
import sys
from unittest.mock import patch


class _Column:
    """The quimb two-site split calls .toarray() on the optimized column."""

    def __init__(self, vector):
        self.vector = vector

    def toarray(self):
        return self.vector


def _solve(qtn, xp, sparse, op, initial, cap, count, cutoff, tol, k, check):
    """Return the final MPS tensors in lpr order. Also used for CPU adapter checks."""
    module = sys.modules[qtn.DMRG2.__module__]
    stats = dict(dense=0, iterative=0, actions=0)

    class Boundary(module.MovingEnvironment):
        def init_non_segment(self, start, stop):
            super().init_non_segment(start, stop)
            for tag in ("_LEFT", "_RIGHT"):
                self.tnc[tag].apply_to_arrays(xp.asarray)

    class DMRG(qtn.DMRG2):
        def form_local_ops(self, i, dims, lix, uix):
            # Dense GPU solvers are convenient at small sizes, including
            # the first sweep where Krylov vectors can be linearly dependent.
            self.opts["local_eig_ham_dense"] = math.prod(dims) <= 128
            return super().form_local_ops(i, dims, lix, uix)

        def _eigs(self, A, B=None, v0=None):
            if self.which != "SA" or B is not None:
                raise ValueError("Only open-chain DMRG2 ground states are supported")
            check(v0)
            if isinstance(A, xp.ndarray):
                check(A)
                stats["dense"] += 1
                w, v = xp.linalg.eigh(A)
            else:
                stats["iterative"] += 1
                for t in A._tensors:
                    check(t.data)

                def matvec(x):
                    # Call the quimb action directly. Its inherited SciPy
                    # LinearOperator.matvec would convert the input to NumPy.
                    y = A._matvec(x)
                    check(y)
                    stats["actions"] += 1
                    return y

                operator = sparse.LinearOperator(A.shape, matvec=matvec, dtype=A.dtype)
                w, v = sparse.eigsh(
                    operator,
                    k=1,
                    which="SA",
                    v0=xp.ascontiguousarray(v0.ravel()),
                    ncv=k,
                    maxiter=k + 3 * (k - 1),
                    tol=tol,
                )
            check(v)
            return w[0], _Column(v[:, 0])

    h, x = op.copy(), initial.copy()
    for network in (h, x):
        network.apply_to_arrays(xp.asarray)
        for a in network.arrays:
            check(a)

    backend = xp.__name__
    with (
        patch.object(module, "MovingEnvironment", Boundary),
        qtn.contract_backend(backend),
        qtn.tensor_linop_backend(backend),
    ):
        solver = DMRG(h, bond_dims=cap, cutoffs=cutoff, p0=x)
        solver.opts.update(bond_compress_cutoff_mode="rsum2")
        solver.solve(sweep_sequence="RL", max_sweeps=2 * count, tol=0, suppress_warnings=False)

    if len(solver.energies) != 2 * count:
        raise RuntimeError("Incomplete quimb sweep")
    state = solver.state
    state.permute_arrays("lpr")
    tensors = list(state.arrays)
    for a in tensors:
        check(a)
    tensors[0] = tensors[0][None, :, :]
    tensors[-1] = tensors[-1][:, :, None]
    return tensors, stats


def methods(qtn, gs, a, info, qh, qx, h, x):
    """Both solvers start on the host and return a complete host MPS."""
    import cupy as cp
    import cupyx.scipy.sparse.linalg as sparse

    runtime = cp.cuda.runtime
    if bool(runtime.is_hip) != (a.backend == "rocm"):
        raise RuntimeError("Requested backend does not match the installed CuPy runtime")
    device = runtime.getDevice()
    dtype = cp.dtype(a.dmrg_dtype)
    info.update(
        cupy=cp.__version__,
        runtime=runtime.runtimeGetVersion(),
        device=runtime.getDeviceProperties(device)["name"].decode(),
        device_id=device,
        peer="quimb.DMRG2 + CuPy eigsh/eigh",
        peer_dense_limit=128,
        local_cycles=4,
    )
    tol, k, cutoff = info["tolerance"], info["krylov"], info["cutoff"]

    def check(t):
        if not isinstance(t, cp.ndarray) or t.device.id != device or t.dtype != dtype:
            raise RuntimeError(f"Expected {dtype} on device {device}, got {type(t)} {t.dtype}")

    def peer(cap, count):
        tensors, stats = _solve(qtn, cp, sparse, qh, qx, cap, count, cutoff, tol, k, check)
        updates = stats["dense"] + stats["iterative"]
        if updates != 2 * count * (a.sites - 1):
            raise RuntimeError("Incomplete quimb updates")
        return (
            [cp.asnumpy(t) for t in tensors],
            count,
            dict(
                gpu_updates=updates, peer_matvecs=stats["actions"], peer_krylov=stats["iterative"]
            ),
        )

    def magic(cap, count):
        original = gs._Local.solve
        updates = 0

        def audited(local, v, *args, **kwargs):
            nonlocal updates
            check(v)
            check(local.left)
            check(local.right_t)
            updates += 1
            return original(local, v, *args, **kwargs)

        with patch.object(gs._Local, "solve", audited):
            r = gs.dmrg(
                h,
                x,
                sweeps=count,
                initial_jitter=0,
                early_stop=False,
                local_restarts=4,
                real_if_possible=a.dmrg_dtype == "float64",
                backend=a.backend,
                max_bond=cap,
                cutoff=cutoff,
                tolerance=tol,
                krylov_dimension=k,
            )
        if updates != 2 * count * (a.sites - 1) or len(r.sweep_energies) != count:
            raise RuntimeError("Incomplete MagicQ updates")
        return r.state.to_cpu().tensors(), count, dict(gpu_updates=updates)

    def synchronized(fn):
        def run(cap, count):
            result = fn(cap, count)
            cp.cuda.get_current_stream().synchronize()
            return result

        return run

    cp.cuda.get_current_stream().synchronize()
    return {
        f"quimb_{a.backend}_cupy": synchronized(peer),
        f"magicq_{a.backend}": synchronized(magic),
    }
