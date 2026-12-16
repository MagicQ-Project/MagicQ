"""Fixed-sweep CTMRG accuracy and timing on the same complex 2x2 iPEPS cells."""

import argparse
import json
from time import perf_counter

import numpy as np


def _yastn_case(cell, rank, steps, backend):
    """Peer implementation with YASTN's default 2x2 projector and sweep order."""
    import yastn
    import yastn.tn.fpeps as fp

    use_gpu = backend != "numpy"
    if use_gpu:
        import cupy as cp
        import torch

        device = f"cuda:{cp.cuda.runtime.getDevice()}"
        if bool(torch.version.hip) != (backend == "rocm"):
            raise RuntimeError("CuPy and PyTorch must target the same GPU backend")
    else:
        device = "cpu"
    ops = yastn.operators.Spin12(
        sym="dense",
        default_dtype="complex128",
        backend="torch" if use_gpu else "np",
        default_device=device,
    )
    paulis = (ops.x(), ops.y(), ops.z())
    geometry = fp.SquareLattice(dims=(2, 2), boundary="infinite")

    def peer():
        tensors = {}
        for i, t in enumerate(cell.tensors()):
            a = yastn.Tensor(config=ops.config, s=(-1, -1, 1, 1, 1))
            a.set_block(ts=(), Ds=t.shape, val=t)
            tensors[divmod(i, 2)] = a
        psi = fp.Peps(geometry=geometry, tensors=tensors)
        env = fp.EnvCTM(psi, init="eye")
        for _ in range(steps):
            env.update_(opts_svd={"D_total": rank})
        probes = env.measure_1site(paulis)
        values = [probes[key] for key in np.ndindex(2, 2, 3)]
        if use_gpu:
            values = torch.stack(values).detach().cpu().numpy()
        return np.asarray(values).reshape(4, 3)

    return peer


def run(backend="cuda", bond=3, chi=48, sweeps=3, repeats=3, seed=42, peer=False, check_tail=False):
    """One warmup per method. Timings include transfers, diagnostics and synchronization."""
    import magicq as mq

    from magicq import gpu_ctm

    if min(bond, chi, sweeps, repeats) < 1:
        raise ValueError("benchmark dimensions and run counts must be positive")
    report = {"backend": backend, "seed": seed, "numpy": np.__version__, "dtype": "complex128"}
    if backend != "numpy":
        import cupy as cp

        runtime = cp.cuda.runtime
        device = runtime.getDeviceProperties(runtime.getDevice())["name"]
        report.update(
            cupy=cp.__version__, runtime=runtime.runtimeGetVersion(), device=device.decode()
        )

    if peer:
        import yastn

        report["yastn"] = getattr(yastn, "__version__", "unknown")
        report["peer_backend"] = "np" if backend == "numpy" else "torch"
        if backend != "numpy":
            import torch

            report["torch"] = torch.__version__

    def wall(f):
        if backend != "numpy":
            cp.cuda.runtime.deviceSynchronize()
        start = perf_counter()
        out = f()
        if backend != "numpy":
            cp.cuda.runtime.deviceSynchronize()
        return out, (perf_counter() - start) * 1e3

    def case(d, rank, steps):
        rng = np.random.default_rng(seed)
        shape = (d, d, d, d, 2)
        cell = mq.UnitCellIPEPS(
            2, 2, [rng.normal(size=shape) + 1j * rng.normal(size=shape) for _ in range(4)]
        )

        def cpu():
            obs = cell.ctmrg_all(rank, steps, 0.0)
            return np.array([(x.x, x.y, x.z) for x in obs]), obs[0].residual, obs[0].iterations

        def candidate(nsteps=steps):
            result = gpu_ctm.ctmrg(cell, rank, nsteps, 0.0, backend=backend)
            rho = (
                np.stack(result.densities)
                if backend == "numpy"
                else cp.asnumpy(cp.stack(result.densities))
            )
            return np.stack(
                [2 * rho[:, 1, 0].real, 2 * rho[:, 1, 0].imag, (rho[:, 0, 0] - rho[:, 1, 1]).real],
                axis=1,
            ), result

        expected, reference_residual, count = cpu()
        observed, result = candidate()
        if result.iterations != count:
            raise RuntimeError("different numbers of sweeps")
        np.testing.assert_allclose(observed, expected, rtol=0, atol=2e-8)
        np.testing.assert_allclose(result.residual, reference_residual, rtol=0, atol=2e-8)
        timings = {"cpp_cpu": [], backend: []}
        methods = [("cpp_cpu", cpu), (backend, candidate)]
        peer_result = {}
        if peer:
            yastn_case = _yastn_case(cell, rank, steps, backend)
            other = yastn_case()
            if not np.all(np.isfinite(other)):
                raise RuntimeError("nonfinite YASTN measurement")
            peer_result["max_abs_yastn_pauli"] = float(np.max(np.abs(observed - other)))
            peer_result["max_imag_yastn_pauli"] = float(np.max(np.abs(other.imag)))
            timings["yastn"] = []
            methods.append(("yastn", yastn_case))
        for i in range(repeats):
            offset = i % len(methods)
            for name, method in methods[offset:] + methods[:offset]:
                _, elapsed = wall(method)
                timings[name].append(elapsed)
        if peer:
            peer_result["yastn_over_candidate"] = float(
                np.median(timings["yastn"]) / np.median(timings[backend])
            )
        if check_tail:
            next_observed, _ = candidate(steps + 1)
            peer_result["extra_sweep_max_change"] = float(np.max(np.abs(observed - next_observed)))
            if peer:
                next_other = _yastn_case(cell, rank, steps + 1, backend)()
                peer_result["yastn_extra_sweep_max_change"] = float(
                    np.max(np.abs(other - next_other))
                )
        return dict(
            **peer_result,
            tolerance=0.0,
            converged=result.converged,
            min_relative_gap=result.min_relative_gap,
            cell=[2, 2],
            D=d,
            chi=rank,
            sweeps=count,
            largest_bond=result.largest_bond,
            max_abs_pauli=float(np.max(np.abs(observed - expected))),
            residual=result.residual,
            cpp_residual=reference_residual,
            min_eigenvalue=result.min_eigenvalue,
            hermiticity_error=result.hermiticity_error,
            wall_ms=timings,
            cpp_over_candidate=float(np.median(timings["cpp_cpu"]) / np.median(timings[backend])),
        )

    report["small"] = case(2, 8, 4)
    report["target"] = case(bond, chi, sweeps)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("cuda", "rocm", "numpy"), default="cuda")
    parser.add_argument(
        "--peer", action="store_true", help="Include YASTN with NumPy or PyTorch on the same device"
    )
    parser.add_argument(
        "--check-tail",
        action="store_true",
        help="Measure Pauli changes after one extra untimed sweep",
    )
    for flag, default in [("bond", 3), ("chi", 48), ("sweeps", 3), ("repeats", 3), ("seed", 42)]:
        parser.add_argument("--" + flag, type=int, default=default)
    print(json.dumps(run(**vars(parser.parse_args())), indent=2, allow_nan=False))
