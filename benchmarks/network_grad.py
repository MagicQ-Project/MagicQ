"""Evaluate gradients through complete solvers and compare several centered steps."""

import argparse
import json
from time import perf_counter

import numpy as np
import torch

import magicq as mq
from magicq import torch_ctm, torch_mps, torch_sweeps
from magicq.torch import witness2


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=("cpu", "cuda", "rocm"), required=True)
    p.add_argument("--task", choices=("chain", "cell"), required=True)
    p.add_argument("--sites", type=int, default=24)
    p.add_argument("--sweeps", type=int, default=2)
    p.add_argument("--steps", type=int, default=2)
    p.add_argument("--bond", type=int, default=8)
    p.add_argument("--D", type=int, default=2)
    p.add_argument("--chi", type=int, default=8)
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--checkpoint", action="store_true")
    p.add_argument("--threads", type=int, default=2)
    a = p.parse_args()
    if (
        min(a.sites, a.sweeps, a.steps, a.bond, a.D, a.chi, a.repeat, a.threads) < 1
        or a.sites < 4
        or a.sites % 2
    ):
        p.error("Use positive dimensions, counts and an even chain of at least four sites.")
    torch.set_num_threads(a.threads)
    gpu = a.device != "cpu"
    if gpu and (not torch.cuda.is_available() or (a.device == "rocm") != bool(torch.version.hip)):
        raise RuntimeError("The requested GPU is unavailable")
    device = "cuda" if gpu else "cpu"
    meta = dict(
        magicq=mq.__version__,
        torch=torch.__version__,
        torch_cuda=torch.version.cuda,
        hip=torch.version.hip,
        chip=torch.cuda.get_device_name() if gpu else "CPU",
    )

    def sync():
        if gpu:
            torch.cuda.synchronize()

    if a.task == "chain":
        base = [0.73, 0.35, 0.05]
        state = mq.MPS.product("01" * (a.sites // 2))

        def loss(z):
            w = torch_sweeps.xxz(a.sites, z[0])
            g = torch_sweeps.dmrg(w, state, sweeps=a.sweeps, max_bond=a.bond)
            q = torch_sweeps.xxz(a.sites, z[1])
            t = torch_sweeps.tdvp(
                q, g.state, z[2], a.steps, max_bond=a.bond, checkpoint=a.checkpoint
            )
            return torch_mps.local_witness2(t.state, [a.sites // 2 - 1, a.sites // 2]), g.energy
    else:
        base = [0.0, 0.0]
        rng = np.random.default_rng(42)
        shape = (4, a.D, a.D, a.D, a.D, 2)
        raw = rng.normal(size=shape) + 1j * rng.normal(size=shape)
        direction = np.zeros_like(raw)
        direction[-1] = rng.normal(size=shape[1:])
        x, u = [torch.as_tensor(t, device=device) for t in (raw, direction)]

        def loss(z):
            t = x + (z[0] + 1j * z[1]) * u
            result = torch_ctm.ctmrg(
                t, rows=2, cols=2, chi=a.chi, iterations=a.sweeps, checkpoint=a.checkpoint
            )
            return witness2(result.density(0, 0)), result.min_relative_gap

    def step():
        z = torch.tensor(base, dtype=torch.float64, device=device, requires_grad=True)
        value, diag = loss(z)
        grad = torch.autograd.grad(value, z)[0]
        if grad.device != z.device or not torch.isfinite(grad).all():
            raise ArithmeticError("Gradient is nonfinite or on another device")
        return value.item(), float(diag.detach() if torch.is_tensor(diag) else diag), grad.tolist()

    times = []
    trials = []
    for i in range(a.repeat + 1):
        if gpu:
            torch.cuda.reset_peak_memory_stats()
        sync()
        start = perf_counter()
        value, diagnostic, grad = step()
        sync()
        elapsed = perf_counter() - start
        if not i:
            cold = elapsed
        else:
            times.append(elapsed)
            trials.append(
                dict(
                    loss=value,
                    diagnostic=diagnostic,
                    gradient=grad,
                    peak_torch_bytes=torch.cuda.max_memory_allocated() if gpu else None,
                )
            )
    peak = max(t["peak_torch_bytes"] for t in trials) if gpu else None
    gradients = np.array([t["gradient"] for t in trials])

    def estimate(v):
        if a.task == "cell":
            cell = mq.UnitCellIPEPS(2, 2, list(raw + (v[0] + 1j * v[1]) * direction))
            density = cell.ctmrg_density(0, 0, a.chi, a.sweeps, 0.0).data
            return mq.moments(np.ascontiguousarray(density)).witness2
        with torch.no_grad():
            return loss(torch.tensor(v, dtype=torch.float64, device=device))[0].item()

    finite = []
    for h in (1e-4, 1e-5, 1e-6):
        estimates = [
            (estimate(base + d) - estimate(base - d)) / (2 * h) for d in np.eye(len(base)) * h
        ]
        finite.append(
            dict(
                h=h,
                derivative=estimates,
                max_error=float(np.max(np.abs(np.subtract(gradients, estimates)))),
            )
        )
    print(
        json.dumps(
            dict(
                **vars(a),
                **meta,
                loss=value,
                diagnostic=diagnostic,
                gradient=grad,
                finite=finite,
                first_call_seconds=cold,
                trials=trials,
                seconds=times,
                median_seconds=float(np.median(times)),
                peak_torch_bytes=peak,
            ),
            allow_nan=False,
        ),
        flush=True,
    )
    if finite[1]["max_error"] > 2e-6 or np.min(np.abs(gradients)) < 1e-11:
        raise ArithmeticError("Centered gradient check failed")


if __name__ == "__main__":
    main()
