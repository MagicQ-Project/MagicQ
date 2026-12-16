"""Time complete MPS solves against exact open XX-chain observables.

Run from a clean interpreter so thread settings take effect before imports.
The benchmark stops each solver independently at its first passing setting.
"""

import argparse
import importlib
import json
import math
import os
import platform
import statistics
import time


def args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sites", type=int, default=24)
    p.add_argument("--task", choices=["dmrg", "tdvp", "both"], default="both")
    p.add_argument("--backend", choices=["numpy", "cuda", "rocm"], default="numpy")
    p.add_argument("--gpu-peer", action="store_true", help="Compare GPU DMRG with quimb + CuPy")
    p.add_argument("--native", action="store_true", help="Also include the native C++ solver")
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--time", type=float, default=1.0, help="Final TDVP time")
    p.add_argument("--dmrg-dtype", choices=["float64", "complex128"], default="complex128")
    p.add_argument("--energy", type=float, default=1e-7, help="DMRG energy per site error")
    p.add_argument("--local", type=float, default=1e-4, help="Worst two-site trace distance")
    p.add_argument("--dmrg", default="8:2,16:3,32:4,64:6", help="bond:sweeps ladder")
    p.add_argument("--tdvp", default="4:2,8:4,16:8,32:16", help="bond:steps ladder")
    a = p.parse_args()
    if a.gpu_peer and (a.task != "dmrg" or a.native or a.backend == "numpy"):
        p.error("--gpu-peer requires --task dmrg and --backend cuda or rocm, without --native")
    if a.native and a.task != "tdvp" and a.dmrg_dtype != "complex128":
        p.error("The native solver requires --dmrg-dtype complex128")
    if a.sites < 4 or a.sites % 2 or min(a.repeat, a.threads) < 1:
        p.error("Use even chain length >=4 and positive counts")
    if not all(math.isfinite(x) and x > 0 for x in (a.time, a.energy, a.local)):
        p.error("Time and accuracy targets must be finite and positive")
    for key in ("dmrg", "tdvp"):
        try:
            ladder = [tuple(map(int, item.split(":"))) for item in getattr(a, key).split(",")]
        except ValueError:
            p.error("Each ladder needs comma-separated integer pairs")
        if any(len(pair) != 2 or min(pair) < 1 for pair in ladder):
            p.error("Supply positive bond and sweep/step counts")
        setattr(a, key, ladder)
    return a


def emit(**data):
    print(json.dumps(data, allow_nan=False), flush=True)


def exact_pairs(np, n, t=None):
    """Ground state or evolved Néel state. Index 1 denotes an occupied site."""
    levels = np.arange(1, n + 1)
    k = np.pi * levels / (n + 1)
    energies = np.cos(k)
    phi = np.sqrt(2 / (n + 1)) * np.sin(np.outer(levels, k))
    if t is None:
        occupied = phi[:, n // 2 :]
    else:
        occupied = (phi * np.exp(-1j * energies * t)) @ phi[1::2].T
    corr = occupied @ occupied.conj().T
    p = corr.diagonal().real
    hopping = corr.diagonal(1)
    both = p[:-1] * p[1:] - abs(hopping) ** 2
    rho = np.zeros((n - 1, 4, 4), dtype=np.complex128)
    rho[:, 0, 0] = 1 - p[:-1] - p[1:] + both
    rho[:, 1, 1] = p[1:] - both
    rho[:, 2, 2] = p[:-1] - both
    rho[:, 3, 3] = both
    rho[:, 2, 1] = hopping
    rho[:, 1, 2] = hopping.conj()
    return rho


def pairs(np, tensors):
    """Compute every adjacent density in |00>, |01>, |10>, |11> order."""
    n = len(tensors)
    left = np.ones((1, 1), dtype=complex)
    right = [None] * n + [left]
    for i in reversed(range(n)):
        right[i] = sum(a @ right[i + 1] @ a.conj().T for a in tensors[i].transpose(1, 0, 2))
    np.testing.assert_allclose(right[0], 1, rtol=0, atol=1e-7)
    out = np.empty((n - 1, 4, 4), dtype=np.complex128)
    for i in range(n - 1):
        x, y = tensors[i : i + 2]
        ab = (x.reshape(-1, x.shape[-1]) @ y.reshape(y.shape[0], -1)).reshape(x.shape[0], 4, -1)
        flat = ab.transpose(1, 0, 2)
        out[i] = (left.T @ flat @ right[i + 2]).reshape(4, -1) @ flat.reshape(4, -1).conj().T
        left = sum(a.T @ left @ a.conj() for a in x.transpose(1, 0, 2))
    np.testing.assert_allclose(out.trace(axis1=1, axis2=2), 1, rtol=0, atol=1e-7)
    np.testing.assert_allclose(out, out.conj().transpose(0, 2, 1), rtol=0, atol=1e-9)
    return out / right[0].item().real


def check_reference(np, t):
    """Independent six-spin ED checks correlations, complex phases and MPS contraction."""
    n = 6
    h = np.zeros((1 << n, 1 << n))
    for ket in range(1 << n):
        for j in range(n - 1):
            if (ket >> j) & 3 in (1, 2):
                h[ket ^ (3 << j), ket] += 0.5
    e, v = np.linalg.eigh(h)
    quench = (v * np.exp(-1j * e * t)) @ v[int("01" * (n // 2), 2), :]
    rng = np.random.default_rng(129)
    state = rng.normal(size=1 << n) + 1j * rng.normal(size=1 << n)
    state /= np.linalg.norm(state)
    largest = 0.0
    for psi, reference in [
        (v[:, 0], exact_pairs(np, n)),
        (quench, exact_pairs(np, n, t)),
        (state, None),
    ]:
        exact = []
        for j in range(n - 1):
            x = np.moveaxis(psi.reshape([2] * n), (j, j + 1), (0, 1)).reshape(4, -1)
            exact.append(x @ x.conj().T)
        # Build an open MPS with no discarded singular values.
        tensors = []
        rest = psi
        for j in range(n - 1):
            u, s, vh = np.linalg.svd(rest.reshape(-1, 1 << (n - 1 - j)), full_matrices=False)
            tensors.append(u.reshape(-1, 2, len(s)))
            rest = s[:, None] * vh
        tensors.append(rest.reshape(-1, 2, 1))
        for observed in (pairs(np, tensors), reference):
            if observed is not None:
                np.testing.assert_allclose(observed, exact, atol=1e-12, rtol=0)
                largest = max(largest, float(abs(observed - exact).max()))
    return largest


def engines(np, mq, a, task, info):
    from magicq import gpu_sweeps as gs

    n = a.sites
    bits = "01" * (n // 2)
    h = mq.OperatorMPO.xxz(n, 0.0)
    x = mq.MPS.product(bits)
    cutoff, tol, k = 1e-12, 1e-10, 32
    info.update(cutoff=cutoff, tolerance=tol, krylov=k)
    methods = {}
    if task == "dmrg":
        import quimb
        import quimb.tensor as qtn

        info.update(quimb=quimb.__version__, dtype=a.dmrg_dtype)
        qh = qtn.MPO_ham_heis(n, j=(1.0, 1.0, 0.0), cyclic=False).astype(a.dmrg_dtype)
        qx = qtn.MPS_computational_state(bits, dtype=a.dmrg_dtype)

        if a.gpu_peer:
            from chain_gpu_peer import methods as gpu_methods

            return gpu_methods(qtn, gs, a, info, qh, qx, h, x)

        def peer(cap, count):
            solver = qtn.DMRG2(qh, bond_dims=cap, cutoffs=cutoff, p0=qx)
            solver.opts.update(
                local_eig_tol=tol, local_eig_ncv=k, bond_compress_cutoff_mode="rsum2"
            )
            solver.solve(sweep_sequence="RL", max_sweeps=2 * count, tol=0)
            state = solver.state
            state.permute_arrays("lpr")
            tensors = list(state.arrays)
            tensors[0] = tensors[0][None, :, :]
            tensors[-1] = tensors[-1][:, :, None]
            return tensors, len(solver.energies) // 2

        methods["quimb_cpu"] = peer
    else:
        import tenpy
        from tenpy.algorithms.tdvp import TwoSiteTDVPEngine
        from tenpy.models.spins import SpinChain
        from tenpy.networks.mps import MPS

        info.update(tenpy=tenpy.__version__)
        model = SpinChain(dict(L=n, Jx=1.0, Jy=1.0, Jz=0.0, conserve=None))
        # In the uncharged basis, 0 and 1 label down and up respectively.
        init = MPS.from_product_state(
            model.lat.mps_sites(), [0, 1] * (n // 2), dtype="complex128", unit_cell_width=n
        )

        def peer(cap, count):
            state = init.copy()
            options = dict(
                trunc_params=dict(chi_max=cap, svd_min=None, trunc_cut=math.sqrt(cutoff)),
                lanczos_params=dict(N_max=k, P_tol=tol),
            )
            engine = TwoSiteTDVPEngine(state, model, options)
            engine.evolve(count, a.time / count)
            return [
                state.get_B(j, form="B").transpose(["vL", "p", "vR"]).to_ndarray() for j in range(n)
            ], count

        methods["tenpy_cpu"] = peer

    def native(cap, count):
        t = mq.Truncation(cap, cutoff)
        if task == "dmrg":
            r = mq.dmrg(h, x, mq.DmrgOptions(count, k, tol, t, initial_jitter=0))
            return r.state.tensors(), len(r.sweep_energies)
        r = mq.tdvp(h, x, a.time / count, count, mq.TdvpOptions(k, tol, t))
        return r.state.tensors(), count

    def magic(backend):
        def run(cap, count):
            opts = dict(
                max_bond=cap, cutoff=cutoff, tolerance=tol, krylov_dimension=k, backend=backend
            )
            if task == "dmrg":
                r = gs.dmrg(
                    h,
                    x,
                    sweeps=count,
                    initial_jitter=0,
                    early_stop=False,
                    real_if_possible=a.dmrg_dtype == "float64",
                    **opts,
                )
            else:
                r = gs.tdvp(h, x, a.time / count, count, **opts)
            state = r.state if backend == "numpy" else r.state.to_cpu()
            if backend != "numpy":
                cp.cuda.get_current_stream().synchronize()
            return state.tensors(), len(r.sweep_energies) if task == "dmrg" else count

        return run

    if a.native:
        methods["magicq_cpp_cpu"] = native
    methods["magicq_numpy"] = magic("numpy")
    if a.backend != "numpy":
        cp = importlib.import_module("cupy")
        runtime = cp.cuda.runtime
        info.update(
            cupy=cp.__version__,
            runtime=runtime.runtimeGetVersion(),
            device=runtime.getDeviceProperties(runtime.getDevice())["name"].decode(),
        )
        methods["magicq_" + a.backend] = magic(a.backend)
    return methods


def measure(np, a, task, methods):
    n = a.sites
    exact = exact_pairs(np, n, None if task == "dmrg" else a.time)
    energy = math.fsum(math.cos(math.pi * j / (n + 1)) for j in range(n // 2 + 1, n + 1))
    if task == "dmrg":
        np.testing.assert_allclose(energy, exact[:, 1, 2].real.sum(), atol=1e-12, rtol=0)
    search = dict.fromkeys(methods, 0.0)
    winners = {}
    for cap, count in getattr(a, task):
        active = [m for m in methods if m not in winners]
        times = {m: [] for m in active}
        passed = dict.fromkeys(active, True)
        for rep in range(a.repeat + 1):
            offset = rep % len(active)
            for m in active[offset:] + active[:offset]:
                start = time.perf_counter()
                result = methods[m](cap, count)
                seconds = time.perf_counter() - start
                tensors, iterations = result[:2]
                audit = result[2] if a.gpu_peer else {}
                if len(tensors) != n:
                    raise RuntimeError("Wrong chain length")
                rho = pairs(np, tensors)
                chi = max(t.shape[-1] for t in tensors)
                if chi > cap or not np.isfinite(rho).all():
                    raise ArithmeticError("Invalid state or bond")
                local = float(np.abs(np.linalg.eigvalsh(rho - exact)).sum(axis=1).max() / 2)
                err = abs(float(rho[:, 1, 2].real.sum()) - energy) / n if task == "dmrg" else None
                ok = local <= a.local and (err is None or err <= a.energy)
                passed[m] &= ok
                emit(
                    task=task,
                    solver=m,
                    cap=cap,
                    count=count,
                    rep=rep,
                    seconds=seconds,
                    bond=chi,
                    actual_count=iterations,
                    trace_distance=local,
                    energy_error_per_site=err,
                    passed=ok,
                    **audit,
                )
                if rep:
                    times[m].append(seconds)
        for m in active:
            seconds = statistics.median(times[m])
            search[m] += seconds
            if passed[m]:
                winners[m] = dict(
                    cap=cap,
                    count=count,
                    median_seconds=seconds,
                    search_seconds=search[m],
                    min_seconds=min(times[m]),
                    max_seconds=max(times[m]),
                )
        if len(winners) == len(methods):
            break
    emit(
        task=task,
        matched=len(winners) == len(methods),
        results=winners,
        missed=[m for m in methods if m not in winners],
    )
    return len(winners) == len(methods)


def main():
    a = args()
    for name in (
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OMP_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "QUIMB_NUM_THREAD_WORKERS",
        "NUMBA_NUM_THREADS",
    ):
        os.environ[name] = str(a.threads)
    import numpy as np
    import magicq as mq

    emit(
        **vars(a),
        magicq=mq.__version__,
        numpy=np.__version__,
        machine=platform.machine(),
        ed_max_abs=check_reference(np, a.time),
    )
    ok = True
    for task in ("dmrg", "tdvp") if a.task == "both" else [a.task]:
        versions = {}
        methods = engines(np, mq, a, task, versions)
        emit(task=task, **versions)
        ok &= measure(np, a, task, methods)
    if not ok:
        raise SystemExit("Accuracy target missed. No speed ratio for incomplete groups.")


if __name__ == "__main__":
    main()
