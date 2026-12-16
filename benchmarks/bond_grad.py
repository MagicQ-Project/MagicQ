"""Exact differentiable MPS contraction with a full-rank virtual plateau."""

import argparse
import gc
import importlib.util
import json
import math
import statistics
import time

import torch as t

import magicq as mq
from magicq import torch_mps as tm
from magicq.torch import witness2


def emit(**kw):
    print(json.dumps(kw, allow_nan=False), flush=True)


def chain(n, chi, device):
    # The ramps produce an exact maximally entangled register. On the plateau
    # each Kraus matrix is proportional to a unitary, so no Schmidt value decays.
    width = chi.bit_length() - 1
    options = dict(dtype=t.complex128, device=device)
    ramp = [t.eye(2**k, **options).view(-1, 2, 2**k) for k in range(1, width + 1)]
    left = [x / math.sqrt(2) for x in ramp]
    right = [x.transpose(0, 2).contiguous() for x in reversed(ramp)]
    j = t.arange(chi, dtype=t.float64, device=device)
    fourier = t.exp((2j * math.pi / chi) * ((j[:, None] * j) % chi)) / math.sqrt(chi)
    parity = (1 - 2 * (j % 2))[:, None]
    bulk = []
    for i in range(n - 2 * width):
        u = fourier * t.exp(1j * j * (i + 1) / chi)
        bulk.append(t.stack([math.sqrt(0.8) * u, math.sqrt(0.2) * parity * u], dim=1))
    return [x.requires_grad_() for x in left + bulk + right]


def reference(angle):
    x = 0.6 * math.sin(angle)
    z = 0.6 * math.cos(angle)
    return 3 * math.log2(0.68) - math.log2((1 + x**4 + z**4) / 2)


def path(n, q):
    # A quimb partial trace has the n ket tensors followed by the n bra tensors.
    # Contract from both ends, never building a four-bond transfer matrix.
    labels = list(range(2 * n))
    order = []

    def merge(a, b):
        order.append((labels.index(a), labels.index(b)))
        labels.remove(a)
        labels.remove(b)
        labels.append(a)

    merge(0, n)
    for i in range(1, q + 1):
        merge(0, i)
        merge(0, n + i)
    merge(n - 1, 2 * n - 1)
    for i in range(n - 2, q, -1):
        merge(n - 1, i)
        merge(n - 1, n + i)
    merge(0, n - 1)
    return tuple(order)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--sites", type=int, default=48)
    p.add_argument("--bond", type=int, default=512)
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--old", help="Optional path to the unmodified 0.5.0 torch_mps.py")
    p.add_argument("--no-peer", action="store_true")
    a = p.parse_args()
    n, chi = a.sites, a.bond
    if chi < 2 or chi & (chi - 1) or n < 2 * chi.bit_length() or a.repeat < 1:
        p.error("Use a power-of-two bond, space for two ramps and a plateau, and repeat >= 1.")
    q = n // 2
    cuda = a.device == "cuda"
    xs = chain(n, chi, a.device)
    theta = 0.37
    angle = t.tensor(theta, device=a.device, dtype=t.float64, requires_grad=True)
    h = 1e-5
    fd = (reference(theta + h) - reference(theta - h)) / (2 * h)
    methods = {
        "magicq": lambda v: tm.reduced(v, q, validate=False),
        "magicq_checkpoint": lambda v: tm.reduced(v, q, validate=False, checkpoint=True),
    }
    meta = {}
    if not a.no_peer:
        import quimb
        import quimb.tensor as qtn

        meta["quimb"] = quimb.__version__
        order = path(n, q)

        def peer(v):
            psi = qtn.MatrixProductState([v[0][0], *v[1:-1], v[-1][..., 0]], shape="lpr")
            return psi.partial_trace_exact((q,), optimize=order, backend="torch", tags=all)

        methods["quimb_exact"] = peer
    if a.old:
        spec = importlib.util.spec_from_file_location("magicq._baseline", a.old)
        old = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(old)
        methods["magicq_05"] = lambda v: old.reduced(v, q, validate=False)
    emit(
        sites=n,
        chi=chi,
        plateau_sites=n - 2 * (chi.bit_length() - 1),
        dtype="complex128",
        magicq=mq.__version__,
        torch=t.__version__,
        device=t.cuda.get_device_name() if cuda else "cpu",
        cuda=t.version.cuda,
        hip=t.version.hip,
        witness=reference(theta),
        finite_difference=fd,
        input_bytes=sum(x.numel() * x.element_size() for x in xs),
        **meta,
    )

    def sync():
        if cuda:
            t.cuda.synchronize()

    def run(reduce):
        c, s = (angle / 2).cos(), (angle / 2).sin()
        gate = t.stack([c, -s, s, c]).reshape(2, 2).to(t.complex128)
        v = xs.copy()
        v[q] = gate @ v[q]
        rho = reduce(v)
        loss = witness2(rho, validate=False)
        return loss.detach(), t.autograd.grad(loss, [angle, *xs])

    ref = None
    for name, reduce in methods.items():
        gc.collect()
        if cuda:
            t.cuda.empty_cache()
        run(reduce)
        sync()
        samples = []
        for trial in range(a.repeat):
            sync()
            base = t.cuda.memory_allocated() if cuda else 0
            if cuda:
                t.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            val, grads = run(reduce)
            sync()
            elapsed = time.perf_counter() - start
            peak = t.cuda.max_memory_allocated() if cuda else None
            error = abs(val.item() - reference(theta))
            ad_error = abs(grads[0].item() - fd)
            if ref is None:
                ref = [x.detach().cpu() for x in grads[1:]]
            delta = (
                t.stack([(x.cpu() - y).abs().amax() for x, y in zip(grads[1:], ref)]).amax().item()
            )
            passed = error < 1e-10 and ad_error < 1e-8 and delta < 1e-9
            emit(
                method=name,
                trial=trial,
                seconds=elapsed,
                peak_allocated=peak,
                extra_allocated=peak - base if cuda else None,
                value_error=error,
                ad_error=ad_error,
                max_gradient_delta=delta,
                passed=passed,
            )
            if not passed:
                raise ArithmeticError("Failed witness or gradient check")
            samples.append(elapsed)
            del val, grads
        emit(method=name, median_seconds=statistics.median(samples))


if __name__ == "__main__":
    main()
