"""Forward + backward wall times against a separate PyTorch Pauli decomposition."""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import time

import numpy as np
import torch as t

import magicq
from magicq import torch as mq


def decomposition(x):
    """Independent Pauli transform by recursive local trace. No Walsh factors."""
    d = x.shape[-1]
    mixed = x.ndim == 2
    a = x if mixed else x[:, None] * x.conj()[None, :]
    size = d
    while size > 1:
        size //= 2
        block = a.reshape(-1, size, 2, size, 2)
        aa, ab = block[:, :, 0, :, 0], block[:, :, 0, :, 1]
        ba, bb = block[:, :, 1, :, 0], block[:, :, 1, :, 1]
        a = t.stack((aa + bb, ab + ba, (ab - ba) * 1j, aa - bb), dim=1)
    f = a.real.pow(4).sum() / d
    if mixed:
        return 3 * (x.real.square().sum() + x.imag.square().sum()).log2() - f.log2()
    return -f.log2()


def hardware(name):
    if name == "mps":
        if not t.backends.mps.is_available():
            raise RuntimeError("Metal unavailable")
        return (
            "mps",
            t.mps.synchronize,
            getattr(t.backends.mps, "get_name", lambda: platform.machine())(),
        )
    if name in ("cuda", "rocm"):
        if not t.cuda.is_available() or (name == "rocm") != bool(t.version.hip):
            raise RuntimeError(
                f"{name} requested but torch reports CUDA {t.version.cuda}, HIP {t.version.hip}"
            )
        return "cuda", t.cuda.synchronize, t.cuda.get_device_name()
    return "cpu", lambda: None, platform.processor()


def case(args, n, mixed):
    rng = np.random.default_rng(args.seed + n)

    def unit():
        z = rng.normal(size=2**n) + 1j * rng.normal(size=2**n)
        return z / np.linalg.norm(z)

    u, v, w = unit(), unit(), unit()

    def path(theta):
        z = u + theta * v
        z /= np.linalg.norm(z)
        if mixed:
            return 0.65 * np.outer(z, z.conj()) + 0.35 * np.outer(w, w.conj())
        return z

    def oracle(theta):
        m = magicq.moments(path(theta), threads=4)
        return m.witness2 if mixed else m.sre2

    dev, sync, chip = hardware(args.device)
    dtype = t.complex128 if args.double else t.complex64
    x = t.tensor(path(0), device=dev, dtype=dtype, requires_grad=True)
    cost = mq.witness2 if mixed else mq.sre2
    methods = {"magicq": lambda x: cost(x, validate=False, rows=args.rows)}
    if n <= args.max_reference:
        methods["torch_trace"] = decomposition

    def run(fn):
        value = fn(x)
        (grad,) = t.autograd.grad(value, x)
        assert value.device == grad.device == x.device
        return value.detach(), grad

    eps = 1e-5
    derivative = (oracle(eps) - oracle(-eps)) / (2 * eps)
    true = oracle(0)
    direction = (path(eps) - path(-eps)) / (2 * eps)
    abs_tol = 1e-7 if args.double else 2e-4
    check = {}
    for name, fn in methods.items():
        value, grad = run(fn)
        slope = float(np.vdot(grad.cpu().numpy(), direction).real)
        check[name] = {
            "value_error": abs(float(value) - true),
            "directional_error": abs(slope - derivative),
        }
        if not t.isfinite(grad).all() or not max(check[name].values()) < abs_tol:
            raise RuntimeError(f"{name} numerical mismatch at n={n}: {check}")
        if name == "magicq":
            expected_grad = grad
        else:
            t.testing.assert_close(grad, expected_grad, rtol=abs_tol, atol=abs_tol)
        run(fn)
    sync()
    ms = {name: [] for name in methods}
    for k in range(args.repeats):
        for name in list(methods)[:: (-1 if k % 2 else 1)]:
            start = time.perf_counter()
            run(methods[name])
            sync()
            ms[name].append((time.perf_counter() - start) * 1000)
    medians = {name: statistics.median(times) for name, times in ms.items()}
    print(
        json.dumps(
            dict(
                operation="witness2" if mixed else "sre2",
                n=n,
                rows=args.rows,
                seed=args.seed,
                device=args.device,
                chip=chip,
                system=platform.platform(),
                torch=t.__version__,
                numpy=np.__version__,
                cuda=t.version.cuda,
                hip=t.version.hip,
                dtype=str(dtype),
                value_cpp=true,
                directional_cpp=derivative,
                checks=check,
                median_ms=medians,
                forward_backward_ms=ms,
            ),
            allow_nan=False,
        ),
        flush=True,
    )


def step_sweep(args):
    """Condition the finite-difference comparison on an entangled state."""
    from magicq import torch_mps as tm

    dev, _, chip = hardware(args.device)
    dtype = t.complex128 if args.double else t.complex64
    zero = t.tensor([1.0, 0.0], device=dev, dtype=dtype).reshape(1, 2, 1)
    plus = t.ones_like(zero) / 2**0.5
    cx = t.eye(4, device=dev, dtype=dtype)[[0, 3, 2, 1]]
    pair = tm.apply_gate([plus, zero], cx, [0, 1])
    for mixed in (False, True):

        def cpp(angle):
            state = magicq.State.zero(2)
            magicq.Circuit(2).h(0).cnot(0, 1).ry(0, angle).apply(state)
            if mixed:
                rho = magicq.Density.pure(state)
                rho.depolarize(0, 0.11)
                return magicq.moments(rho).witness2
            return magicq.moments(state).sre2

        def loss(angle):
            c, s = (angle / 2).cos(), (angle / 2).sin()
            ry = t.stack([c, -s, s, c]).reshape(2, 2).to(dtype)
            rotated = tm.apply_gate(pair, ry, 0)
            rho = tm.reduced(rotated, [0, 1])
            if mixed:
                rho = mq.depolarize(rho, 0, 0.11)
            return mq.witness2(rho)

        theta = zero.real.new_tensor(0.46, requires_grad=True)
        slope = float(t.autograd.grad(loss(theta), theta)[0])
        exact = (cpp(0.46001) - cpp(0.45999)) / 2e-5
        if abs(slope - exact) > (1e-8 if args.double else 3e-5):
            raise RuntimeError("Bell-pair derivative mismatch")
        with t.no_grad():
            for h in (
                0.1,
                0.03,
                0.01,
                0.003,
                0.001,
                0.0003,
                0.0001,
                0.00003,
                0.00001,
                0.000003,
                0.000001,
            ):
                native = float((loss(theta + h) - loss(theta - h)) / (2 * h))
                reference = (cpp(0.46 + h) - cpp(0.46 - h)) / (2 * h)
                print(
                    json.dumps(
                        dict(
                            device=args.device,
                            chip=chip,
                            system=platform.platform(),
                            torch=t.__version__,
                            dtype=str(dtype),
                            operation="rotated_bell_pair",
                            angle=0.46,
                            noise=0.11 if mixed else 0.0,
                            step=h,
                            grad=slope,
                            grad_error=abs(slope - exact),
                            cpp_fd=reference,
                            device_fd=native,
                            device_fd_error=abs(native - exact),
                            cpu_double_reference=exact,
                        ),
                        allow_nan=False,
                    ),
                    flush=True,
                )


def chain_case(args, bond):
    from magicq import torch_mps as tm

    n = args.chain_sites
    dev, sync, chip = hardware(args.device)
    rng = np.random.default_rng(args.seed + n + bond)

    def site(j):
        dl = min(bond, 2 ** min(j, n - j))
        dr = min(bond, 2 ** min(j + 1, n - 1 - j))
        shape = (2 * dr, dl)
        z = rng.normal(size=shape) + 1j * rng.normal(size=shape)
        return np.linalg.qr(z)[0].T.reshape(dl, 2, dr).copy()

    # Right-isometric tensors give a normalized independent C++ input.
    chain = [site(j) for j in range(n)]
    keep = [n // 3, 2 * n // 3]
    rho = magicq.MPS(chain).reduced(keep).elements()
    # The local state of a random large-bond chain is almost maximally mixed.
    # A fixed local filter gives an angle gradient with a useful signal.
    bias = 0.31
    chain[keep[0]][:, 1, :] *= bias
    mask = np.array([1, bias, 1, bias])
    rho = rho * mask[:, None] * mask[None, :]
    rho /= np.trace(rho)
    angle = 0.46

    def oracle(theta):
        block = magicq.Density.from_matrix(rho)
        magicq.Circuit(2).ry(0, theta).apply(block)
        return magicq.moments(block).witness2

    dtype = t.complex128 if args.double else t.complex64
    tensors = [t.tensor(v, dtype=dtype, device=dev, requires_grad=True) for v in chain]
    theta = tensors[0].real.new_tensor(angle, requires_grad=True)

    def run():
        c, s = (theta / 2).cos(), (theta / 2).sin()
        g = t.stack([c, -s, s, c]).reshape(2, 2).to(dtype)
        out = tm.apply_gate(tensors, g, keep[0], validate=False)
        value = tm.local_witness2(out, keep, validate=False)
        gradients = t.autograd.grad(value, [theta, *tensors])
        return value.detach(), gradients

    value, grad = run()
    expected = oracle(angle)
    slope = (oracle(angle + 1e-5) - oracle(angle - 1e-5)) / 2e-5
    err = abs(float(value) - expected)
    derr = abs(float(grad[0]) - slope)
    if not bool(t.stack([t.isfinite(v).all() for v in grad]).all()) or not max(err, derr) < (
        1e-7 if args.double else 2e-4
    ):
        raise RuntimeError(f"MPS mismatch at N={n}, bond={bond}")
    del grad
    run()
    sync()
    samples = []
    for _ in range(args.repeats):
        start = time.perf_counter()
        run()
        sync()
        samples.append((time.perf_counter() - start) * 1000)
    print(
        json.dumps(
            dict(
                operation="mps_witness2",
                device=args.device,
                chip=chip,
                system=platform.platform(),
                torch=t.__version__,
                numpy=np.__version__,
                cuda=t.version.cuda,
                hip=t.version.hip,
                dtype=str(dtype),
                n=n,
                bond=bond,
                seed=args.seed,
                keep=keep,
                angle=angle,
                filter_amplitude=bias,
                value_cpp=expected,
                angle_grad_cpp=slope,
                value_error=err,
                angle_grad_error=derr,
                median_ms=statistics.median(samples),
                forward_backward_ms=samples,
            ),
            allow_nan=False,
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cuda", "rocm", "mps", "cpu"], required=True)
    parser.add_argument("--sizes", type=int, nargs="+", default=[8, 10, 12])
    parser.add_argument(
        "--max-mixed", type=int, default=8, help="Max qubits for cubic CPU density validation"
    )
    parser.add_argument(
        "--max-reference", type=int, default=10, help="Max qubits for torch_trace timings"
    )
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--seed", type=int, default=1203)
    parser.add_argument("--rows", type=int)
    parser.add_argument("--double", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--step-sweep", action="store_true", help="Sweep finite differences on a Bell pair"
    )
    mode.add_argument("--chain-sites", type=int, help="Benchmark MPS gradients on this many sites")
    parser.add_argument("--chain-bonds", nargs="+", type=int, default=[32, 64])
    args = parser.parse_args()
    if args.double and args.device == "mps":
        parser.error("Metal requires single precision")
    if min(args.sizes + [args.repeats]) < 1:
        parser.error("sizes and repeats must be positive")
    if args.step_sweep:
        return step_sweep(args)
    if args.chain_sites is not None:
        if args.chain_sites < 3 or min(args.chain_bonds) < 1:
            parser.error("Use at least three sites and positive bond sizes")
        for bond in args.chain_bonds:
            chain_case(args, bond)
        return
    for n in args.sizes:
        case(args, n, False)
        if n <= args.max_mixed:
            case(args, n, True)


if __name__ == "__main__":
    main()
