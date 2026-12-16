"""Hardware acceptance gate for an installed MagicQ wheel. Never emulates a GPU."""

import argparse
import json
import pathlib
import subprocess
import sys

import numpy as np

import magicq as mq


def _network_grad(t, device):
    """Compare on-device reverse mode with independent C++ centered differences."""
    from magicq import torch_ctm, torch_mps, torch_sweeps
    from magicq.torch import witness2

    def check(value, params, reference, tensors):
        (grad,) = t.autograd.grad(value, params)
        if any(v.device != device for v in (*tensors, value, grad, params)):
            raise RuntimeError(f"Solver or gradient left {device}")
        base = params.detach().cpu().numpy()
        step = 1e-5
        fd = np.array(
            [
                (reference(base + d) - reference(base - d)) / (2 * step)
                for d in np.eye(len(base)) * step
            ]
        )
        actual = grad.detach().cpu().numpy()
        if not np.isfinite(actual).all() or np.min(np.abs(actual)) < 1e-8:
            raise ArithmeticError(f"Nonfinite or trivial network gradient on {device}")
        np.testing.assert_allclose(value.item(), reference(base), atol=1e-9, rtol=0)
        np.testing.assert_allclose(actual, fd, atol=2e-7, rtol=1e-6)
        return dict(
            witness2=value.item(),
            gradient=actual.tolist(),
            max_error=float(np.max(np.abs(actual - fd))),
        )

    state = mq.MPS.product("0101")

    def chain_cpu(z):
        g = mq.dmrg(mq.OperatorMPO.xxz(4, z[0]), state, mq.DmrgOptions(2, initial_jitter=0))
        run = mq.tdvp(mq.OperatorMPO.xxz(4, z[1]), g.state, z[2], 2)
        return mq.moments(run.state.reduced([1, 2])).witness2

    p = t.tensor([0.73, 0.35, 0.07], dtype=t.float64, device=device, requires_grad=True)
    g = torch_sweeps.dmrg(torch_sweeps.xxz(4, p[0]), state, sweeps=2, max_bond=4)
    run = torch_sweeps.tdvp(torch_sweeps.xxz(4, p[1]), g.state, p[2], 2, max_bond=4)
    chain = check(torch_mps.local_witness2(run.state, [1, 2]), p, chain_cpu, g.state + run.state)

    # Perturb only the opposite corner. The derivative must cross the environment.
    rng = np.random.default_rng(823)
    shape = (4, 2, 2, 2, 2, 2)
    raw = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    direction = np.zeros_like(raw)
    direction[3] = rng.normal(size=shape[1:])

    def cell_cpu(z):
        cell = mq.UnitCellIPEPS(2, 2, list(raw + (z[0] + 1j * z[1]) * direction))
        return mq.moments(cell.ctmrg_density(0, 0, 7, 3, 0.0).data).witness2

    q = t.zeros(2, dtype=t.float64, device=device, requires_grad=True)
    x = t.as_tensor(raw, device=device) + (q[0] + 1j * q[1]) * t.as_tensor(direction, device=device)
    c = torch_ctm.ctmrg(x, 2, 2, chi=7, iterations=3)
    cell = check(witness2(c.density(0, 0)), q, cell_cpu, c.densities)
    return dict(device=str(device), chain=chain, cell=cell)


def _verify_devices(t, cp, count):
    if t.cuda.device_count() != count:
        raise RuntimeError("PyTorch and CuPy report different GPU counts")
    results = []
    buses = set()
    for i in range(count):
        with cp.cuda.Device(i) as gpu, t.cuda.device(i):
            bus = gpu.pci_bus_id
            if bus in buses:
                raise RuntimeError("Multiple visible devices share one physical PCI address")
            buses.add(bus)
            device = t.device("cuda", i)
            x = t.ones(1, device=device)
            # Query the owner of a live PyTorch allocation through CuPy.
            owner = cp.cuda.UnownedMemory(x.data_ptr(), x.element_size(), x).device_id
            if not i == owner == cp.cuda.runtime.getDevice() == t.cuda.current_device():
                raise RuntimeError(f"GPU ownership mismatch on {device}")
            results.append(dict(pci_bus_id=bus, **_network_grad(t, device)))
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("target", choices=("cuda12", "cuda13", "rocm", "metal"))
    p.add_argument("--devices", type=int, default=1)
    p.add_argument("--torch", action="store_true", help="Also require PyTorch on CUDA")
    p.add_argument(
        "--network-grad",
        action="store_true",
        help="Require PyTorch and verify DMRG, TDVP and CTMRG gradients on every visible CUDA or HIP device",
    )
    args = p.parse_args()
    if args.network_grad and args.target == "metal":
        p.error("--network-grad requires complex128 on CUDA or HIP.")
    report = dict(magicq=mq.__version__, target=args.target)
    if args.devices < 1 or args.target == "metal" and args.devices != 1:
        p.error("Specify a positive device count. Metal accepts one device.")
    if args.target != "metal":
        import cupy as cp
        from magicq import multi_gpu, gpu_ctm, gpu_sweeps

        runtime = cp.cuda.runtime
        count = runtime.getDeviceCount()
        if bool(runtime.is_hip) != (args.target == "rocm") or count < args.devices:
            raise RuntimeError("Wrong GPU platform or too few physical devices.")
        version = runtime.runtimeGetVersion()
        report.update(
            cupy=cp.__version__,
            runtime=version,
            visible=count,
            gpus=[runtime.getDeviceProperties(i)["name"].decode() for i in range(count)],
        )
        if not runtime.is_hip:
            want = int(args.target[-2:])
            local = cp.cuda.get_local_runtime_version()
            rtc = cp.cuda.nvrtc.getVersion()
            report.update(nvrtc=rtc, loaded_runtime=local)
            if not version // 1000 == local // 1000 == rtc[0] == want:
                raise RuntimeError(f"Expected CUDA {want}, observed {report}")
            x = mq.State.plus(13)
            mq.Circuit(13).t(0).apply(x)
            f = multi_gpu.moments(x, devices=list(range(args.devices)))
            np.testing.assert_allclose(f.sre2, np.log2(4 / 3), atol=1e-11, rtol=0)
        backend = "rocm" if runtime.is_hip else "cuda"
        state = mq.MPS.product("010101")
        h = mq.OperatorMPO.xxz(6)
        result = gpu_sweeps.dmrg(h, state, backend=backend)
        np.testing.assert_allclose(
            result.sweep_energies[-1], mq.dmrg(h, state).sweep_energies[-1], atol=1e-8, rtol=0
        )
        dyn = gpu_sweeps.tdvp(h, result.state, 0.02, 1, backend=backend)
        np.testing.assert_allclose(dyn.energies[-1], result.sweep_energies[-1], atol=1e-8, rtol=0)
        tensor = np.array([1, 1j]).reshape(1, 1, 1, 1, 2) / np.sqrt(2)
        cell = mq.UnitCellIPEPS(1, 1, [tensor])
        cells = gpu_ctm.batch_ctmrg(
            [cell] * args.devices, chi=2, backend=backend, devices=list(range(args.devices))
        )
        for r in cells:
            np.testing.assert_allclose(r.density(0, 0), np.outer(tensor, tensor.conj()), atol=1e-10)
    if args.network_grad or args.torch or args.target in ("metal", "rocm"):
        import torch as t

        if args.target == "metal":
            if not t.backends.mps.is_available():
                raise RuntimeError("Metal unavailable.")
            device = "mps"
        else:
            if not t.cuda.is_available() or bool(t.version.hip) != (args.target == "rocm"):
                raise RuntimeError("Unexpected Torch build or missing device.")
            if args.target.startswith("cuda") and int(t.version.cuda.split(".")[0]) != want:
                raise RuntimeError("PyTorch uses a different CUDA major version.")
            device = "cuda"
        report.update(torch=t.__version__, hip=t.version.hip, torch_cuda=t.version.cuda)
        v = t.tensor([1, 1j], dtype=t.complex64, device=device, requires_grad=True)
        out = mq.measure(v / t.linalg.vector_norm(v))
        out.sre2.backward()
        if v.grad is None or not bool(t.isfinite(v.grad).all()) or v.grad.device != v.device:
            raise ArithmeticError("Invalid gradient or a backend transfer")
        if args.network_grad:
            report["network_grad"] = _verify_devices(t, cp, count)
    print(json.dumps(report), flush=True)
    root = pathlib.Path(__file__).resolve().parents[1]
    subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/python"], cwd=root, check=True)


if __name__ == "__main__":
    main()
