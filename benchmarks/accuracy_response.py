"""Matched-accuracy CTMRG response on the rotated infinite square Ising network."""

import argparse
import json
from statistics import median
from time import perf_counter

import numpy as np
import torch as t

import magicq
from magicq import torch_ctm


def reference(k):
    """Nearest-neighbor correlation and its derivative, evaluated by quadrature."""
    q = np.tanh(2 * k)
    m = 4 * q**2 * (1 - q**2)
    x, w = np.polynomial.legendre.leggauss(96)
    sin2 = np.sin((x + 1) * np.pi / 4) ** 2
    integral = 0.5 * w @ (1 - m * sin2) ** -0.5
    derivative = 0.25 * w @ (sin2 * (1 - m * sin2) ** -1.5)
    bond = (1 + (2 * q**2 - 1) * integral) / (2 * q)
    slope = 4 * q * integral + (2 * q**2 - 1) * derivative * 8 * q * (1 - 2 * q**2)
    return np.array([bond, (slope - 2 * bond) * (1 - q**2) / q])


def setup(device):
    import yastn
    import yastn.tn.fpeps as fp
    from yastn.tn.fpeps.envs.rdm import rdm1x1

    cfg = yastn.make_config(
        sym="dense", default_dtype="complex128", backend="torch", default_device=device
    )
    lattice = fp.SquareLattice(dims=(2, 2), boundary="infinite")
    rng = np.random.default_rng(532)
    rotations = [
        np.linalg.qr(rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)))[0] for _ in range(4)
    ]
    r = t.as_tensor(np.stack(rotations), device=device)
    z = t.tensor([1.0, -1.0, -1.0, 1.0], device=device, dtype=t.float64)
    probe = (r * z) @ r.mH
    up, left, spin = t.tensor(np.indices((2, 2, 2)).reshape(3, -1), device=device)

    def peer(cell, rank):
        tensors = {}
        for i, a in enumerate(cell):
            x = yastn.Tensor(config=cfg, s=(-1, -1, 1, 1, 1))
            x.set_block(ts=(), Ds=tuple(a.shape), val=a)
            tensors[divmod(i, 2)] = x
        psi = fp.Peps(geometry=lattice, tensors=tensors)
        env = fp.EnvCTM(psi, init="eye")
        for _ in range(rank):
            # The exact copy constraint leaves rank-deficient QR factors.
            # Use the supported direct SVD path for a finite backward pass.
            env.update_(opts_svd={"D_total": rank}, use_qr=False)
        return t.stack([rdm1x1(pos, psi, env)[0].to_dense() for pos in np.ndindex(2, 2)])

    def run(name, rank):
        k = t.tensor(0.28, dtype=t.float64, requires_grad=True, device=device)
        a = k.new_zeros((2, 2, 2, 2, 4))
        a[up, left, spin, spin, 2 * spin + left] = (k * (1 - 2 * spin) * (1 - up - left)).exp()
        cell = (a.reshape(-1, 4).to(r.dtype) @ r.mT).reshape(4, 2, 2, 2, 2, 4)
        if name == "magicq":
            rho = t.stack(tuple(torch_ctm.ctmrg(cell, 2, 2, chi=rank, iterations=rank).densities))
        else:
            rho = peer(cell, rank)
        if rho.device != k.device or rho.dtype != t.complex128:
            raise ValueError("Unexpected density device or precision")
        corr = (rho * probe.mT).sum().real / 4
        (slope,) = t.autograd.grad(corr, k)
        return np.array([corr.item(), slope.item()])

    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda", "rocm"], default="cpu")
    parser.add_argument("--repeat", type=int, default=3)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("Positive repeat count required")
    gpu = args.device != "cpu"
    if gpu and (not t.cuda.is_available() or bool(t.version.hip) != (args.device == "rocm")):
        raise RuntimeError("Requested backend unavailable")
    t.set_num_threads(2)
    device = "cuda:0" if gpu else "cpu"
    run = setup(device)
    expected = reference(0.28)
    target = np.array([1e-6, 1e-5])

    def emit(**fields):
        print(json.dumps(fields, allow_nan=False), flush=True)

    emit(
        **vars(args),
        magicq=magicq.__version__,
        torch=t.__version__,
        exact=expected.tolist(),
        tolerance=target.tolist(),
        chip=t.cuda.get_device_name(0) if gpu else "CPU",
    )
    pending = ["magicq", "yastn"]
    for name in pending:
        run(name, 2)
    for rank in [4, 6, 8, 10, 12, 16]:
        samples = {name: [] for name in pending}
        for i in range(args.repeat):
            for name in pending[:: (-1) ** i]:
                if gpu:
                    t.cuda.synchronize()
                    t.cuda.reset_peak_memory_stats()
                start = perf_counter()
                value = run(name, rank)
                if gpu:
                    t.cuda.synchronize()
                elapsed = perf_counter() - start
                samples[name].append(
                    dict(
                        values=value.tolist(),
                        seconds=elapsed,
                        torch_peak_bytes=t.cuda.max_memory_allocated() if gpu else None,
                    )
                )
        for name, trials in samples.items():
            error = np.max(np.abs([s["values"] for s in trials] - expected), axis=0)
            passed = bool(np.all(error <= target))
            emit(
                solver=name,
                rank=rank,
                sweeps=rank,
                trials=trials,
                error=error.tolist(),
                median_seconds=median(s["seconds"] for s in trials),
                passed=passed,
            )
            if passed:
                pending.remove(name)
        if not pending:
            break
    if pending:
        raise SystemExit(f"Missed target: {pending}")


if __name__ == "__main__":
    main()
