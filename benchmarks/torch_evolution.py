"""Paired comparison with an eager PyTorch implementation, on one CUDA GPU.

Both implementations take a normalized state already on GPU and CPU
circuits/probabilities. Both build batched densities and apply local gates
followed by independent single-qubit depolarization after every layer.
Timings include input validation, allocation, dispatch and synchronization.
This benchmark makes no claims about torch.compile or full simulators.
"""

import json
from pathlib import Path
from time import perf_counter

import numpy as np


def torch_noisy(psi, layers, probabilities):
    """Local gate GEMMs and in-place partial-trace channel, complex128."""
    import torch

    if not abs(float(torch.linalg.vector_norm(psi)) - 1) < 1e-10:
        raise ValueError("State norm must be one.")
    if not np.all((probabilities >= 0) & (probabilities <= 1)):
        raise ValueError("Invalid noise probabilities.")
    p = torch.as_tensor(probabilities, device=psi.device)
    decay = (1 - p).reshape(-1, 1, 1, 1, 1, 1, 1)
    half = (p / 2).reshape(-1, 1, 1, 1, 1)
    batch, d = len(p), len(psi)
    n = d.bit_length() - 1
    rho = torch.outer(psi, psi.conj()).expand(batch, -1, -1).clone()
    gates = {}
    for layer in layers:
        if layer.qubits() != n:
            raise ValueError("Circuit size mismatch.")
        for gate in layer.gates():
            sites, unitary = gate.sites(), gate.matrix()
            key = unitary.tobytes()
            if key not in gates:
                gates[key] = torch.tensor(unitary, device=psi.device)
            u = gates[key]
            x = rho.reshape((batch,) + (2,) * (2 * n))
            for end, op in ((n, u), (2 * n, u.conj())):
                axes = tuple(end - q for q in reversed(sites))
                dims = tuple(range(-len(sites), 0))
                tmp = torch.movedim(x, axes, dims)
                x = (tmp.reshape(-1, len(u)) @ op.T).reshape(tmp.shape)
                x = torch.movedim(x, dims, axes)
            rho = x.reshape(batch, d, d).contiguous()
            del x, tmp
        for q in range(n):
            hi, lo = 1 << (n - q - 1), 1 << q
            x = rho.view(batch, hi, 2, lo, hi, 2, lo)
            a, b = x[:, :, 0, :, :, 0, :], x[:, :, 1, :, :, 1, :]
            extra = (a + b).mul_(half)
            x.mul_(decay)
            a.add_(extra)
            b.add_(extra)
            del a, b, extra, x
    return rho


def run(n=11, batch=3, depth=3, repeats=10):
    import cupy as cp
    import magicq as mq
    import torch

    if "__file__" in globals():
        mq.__path__.insert(0, str(Path(__file__).resolve().parents[1] / "python" / "magicq"))
    from magicq.gpu_evolution import noisy_layers

    device = cp.cuda.Device().id
    rng = np.random.default_rng(20261216)
    psi = rng.normal(size=2**n) + 1j * rng.normal(size=2**n)
    psi /= np.linalg.norm(psi)
    torch_input = torch.tensor(psi, device=f"cuda:{device}")
    cuda_input = cp.asarray(psi)
    points = np.linspace(0.002, 0.15, batch)
    layers = [mq.Circuit(n).h(i % n).cnot(n - 1, 0).t(0) for i in range(depth)]

    def candidate():
        return noisy_layers(cuda_input, layers, points, max_bytes=16 * batch * 4**n)

    def reference():
        return torch_noisy(torch_input, layers, points)

    def time_ms(f):
        torch.cuda.synchronize(device)
        start = perf_counter()
        result = f()
        torch.cuda.synchronize(device)
        elapsed = perf_counter() - start
        del result
        return elapsed * 1000

    err = float(cp.max(cp.abs(candidate() - cp.from_dlpack(reference()))))
    assert err < 1e-10, err
    methods = [("magicq", candidate), ("torch", reference)]
    ms = {"magicq": [], "torch": []}
    for _, method in methods:
        time_ms(method)
    for i in range(repeats):
        for name, method in methods[:: (-1 if i % 2 else 1)]:
            ms[name].append(time_ms(method))
    ratio = np.array(ms["torch"]) / np.array(ms["magicq"])
    boot = np.median(rng.choice(ratio, (5000, repeats)), axis=1)
    return {
        "torch": torch.__version__,
        "cupy": cp.__version__,
        "gpu": torch.cuda.get_device_name(device),
        "dtype": "complex128",
        "n": n,
        "batch": batch,
        "depth": depth,
        "ms": ms,
        "max_abs": err,
        "median_torch_over_magicq": float(np.median(ratio)),
        "bootstrap_95": np.quantile(boot, [0.025, 0.975]).tolist(),
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=11)
    parser.add_argument("--batch", type=int, default=3)
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=10)
    print(json.dumps(run(**vars(parser.parse_args()))))
