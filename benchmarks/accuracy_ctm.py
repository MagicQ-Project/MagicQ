"""Time to a prescribed maximum one-site trace distance in a linked infinite Ising PEPS."""

import argparse
import json
from time import perf_counter
from statistics import median

import numpy as np

import magicq as mq
from magicq import gpu_ctm


def correlation(k):
    """Nearest-neighbor expectation from Onsager's internal energy, K below Kc."""
    from scipy.special import ellipkm1

    if not 0 < k < np.arcsinh(1.0) / 2:
        raise ValueError("This benchmark uses the disordered phase.")
    t = np.tanh(2 * k)
    return (1 + 2 / np.pi * (2 * t**2 - 1) * ellipkm1((1 - 2 * t**2) ** 2)) / (2 * t)


def model(k):
    """Each physical index records the spin and its left neighbor in a rotated basis."""
    bond = correlation(k)
    rng = np.random.default_rng(532)
    a = np.zeros((2, 2, 2, 2, 4), dtype=complex)
    for up, left, spin in np.ndindex(2, 2, 2):
        a[up, left, spin, spin, 2 * spin + left] = np.exp(k * (1 - 2 * spin) * (1 - up - left))
    tensors, rho = [], []
    for _ in range(4):
        q, _ = np.linalg.qr(rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)))
        tensors.append(a @ q.T)
        rho.append(q @ np.diag((1 + bond * np.array([1, -1, -1, 1])) / 4) @ q.conj().T)
    return mq.UnitCellIPEPS(2, 2, tensors), np.array(rho)


def trace_distance(actual, exact):
    assert actual.shape == exact.shape
    np.testing.assert_allclose(actual, actual.conj().swapaxes(-1, -2), atol=1e-10, rtol=0)
    np.testing.assert_allclose(actual.trace(axis1=-2, axis2=-1), 1, atol=1e-10, rtol=0)
    return float(0.5 * np.max(np.linalg.svd(actual - exact, compute_uv=False).sum(axis=-1)))


def solvers(cell, backend):
    import yastn
    import yastn.tn.fpeps as fp
    from yastn.tn.fpeps.envs.rdm import rdm1x1

    use_gpu = backend != "numpy"
    if use_gpu:
        import cupy as cp
        import torch

        if bool(torch.version.hip) != (backend == "rocm") or bool(cp.cuda.runtime.is_hip) != (
            backend == "rocm"
        ):
            raise RuntimeError("PyTorch and CuPy must use the requested platform.")
        device = f"cuda:{cp.cuda.runtime.getDevice()}"
    else:
        device = "cpu"
    config = yastn.make_config(
        sym="dense",
        default_dtype="complex128",
        backend="torch" if use_gpu else "np",
        default_device=device,
    )
    geometry = fp.SquareLattice(dims=(2, 2), boundary="infinite")

    def peer(rank, steps):
        tensors = {}
        for i, t in enumerate(cell.tensors()):
            x = yastn.Tensor(config=config, s=(-1, -1, 1, 1, 1))
            x.set_block(ts=(), Ds=t.shape, val=t)
            tensors[divmod(i, 2)] = x
        psi = fp.Peps(geometry=geometry, tensors=tensors)
        env = fp.EnvCTM(psi, init="eye")
        for _ in range(steps):
            env.update_(opts_svd={"D_total": rank})
        data = [rdm1x1(pos, psi, env)[0].to_numpy() for pos in np.ndindex(2, 2)]
        return np.stack(data)

    def ours(rank, steps):
        r = gpu_ctm.ctmrg(cell, rank, steps, 0.0, backend=backend)
        if use_gpu:
            return cp.asnumpy(cp.stack(r.densities))
        return np.stack(r.densities)

    return {"magicq": ours, "yastn": peer}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=("numpy", "cuda", "rocm"), default="numpy")
    p.add_argument("--coupling", type=float, default=0.28)
    p.add_argument("--target", type=float, default=1e-6)
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--ranks", nargs="+", type=int, default=[2, 4, 6, 8, 12, 16, 24, 32])
    a = p.parse_args()
    if not (
        0 < a.target < 1 and a.repeat > 0 and 0 < min(a.ranks) and sorted(set(a.ranks)) == a.ranks
    ):
        p.error("Choose a positive tolerance below one and strictly increasing ranks.")
    cell, exact = model(a.coupling)
    run = solvers(cell, a.backend)

    def emit(**row):
        print(json.dumps(row, allow_nan=False), flush=True)

    def sync():
        if a.backend != "numpy":
            cp.cuda.runtime.deviceSynchronize()

    meta = {}
    if a.backend != "numpy":
        import cupy as cp
        import torch

        meta = dict(
            cupy=cp.__version__,
            torch=torch.__version__,
            runtime=cp.cuda.runtime.runtimeGetVersion(),
            gpu=cp.cuda.runtime.getDeviceProperties(cp.cuda.runtime.getDevice())["name"].decode(),
        )
    emit(
        **vars(a),
        **meta,
        magicq=mq.__version__,
        numpy=np.__version__,
        correlation=correlation(a.coupling),
        dtype="complex128",
        cell=[2, 2],
        physical=4,
        D=2,
    )
    # Exactly one small warmup per library. Include reconstruction and copies in every sample.
    for fn in run.values():
        fn(2, 2)
        sync()
    selected, tot = {}, dict.fromkeys(run, 0.0)
    for rank in a.ranks:
        samples = {name: [] for name in run if name not in selected}
        errors = {name: [] for name in samples}
        for rep in range(a.repeat):
            for name in list(samples)[:: (-1) ** rep]:
                sync()
                t0 = perf_counter()
                rho = run[name](rank, rank)
                sync()
                samples[name].append(perf_counter() - t0)
                errors[name].append(trace_distance(rho, exact))
        for name, x in samples.items():
            tot[name] += median(x)
            error = max(errors[name])
            passed = error <= a.target
            emit(
                solver=name,
                chi=rank,
                steps=rank,
                seconds=x,
                distances=errors[name],
                accepted=passed,
                median=median(x),
                cumulative=tot[name],
            )
            if passed:
                selected[name] = dict(
                    rank=rank,
                    max_distance=error,
                    median_seconds=median(x),
                    cumulative_seconds=tot[name],
                )
        if len(selected) == len(run):
            break
    emit(accepted=selected, unmatched=sorted(set(run) - set(selected)))
    if len(selected) != len(run):
        raise SystemExit("At least one method missed the accuracy target.")


if __name__ == "__main__":
    main()
