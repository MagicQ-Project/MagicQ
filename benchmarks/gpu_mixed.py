"""Compare exact fourth moments of verified mixed states with a tensorized decomposition.

The independent PyTorch baseline repeatedly replaces 2x2 blocks by their four
Pauli coefficients. This materializes an intermediate matrix per step. Both
paths start from the same device-resident Hermitian density, end on the GPU
and skip validation. The reported number includes dispatch and synchronization.
"""

from pathlib import Path
import json
import time

import numpy as np
import cupy as cp
import torch
import magicq as mq

mq.__path__.insert(0, str(Path(__file__).resolve().parents[1] / "python" / "magicq"))
from magicq import gpu


def reference(density):
    data = density
    side = d = len(data)
    while side > 1:
        h = side // 2
        old = data.view(-1, 2, h, 2, h)
        data = torch.empty((len(old), 4, h, h), dtype=density.dtype, device=density.device)
        a, b, c, e = (
            old[:, 0, :, 0, :],
            old[:, 0, :, 1, :],
            old[:, 1, :, 0, :],
            old[:, 1, :, 1, :],
        )
        torch.add(a, e, out=data[:, 0])
        torch.add(b, c, out=data[:, 1])
        torch.sub(b, c, out=data[:, 2])
        data[:, 2].mul_(1j)
        torch.sub(a, e, out=data[:, 3])
        side = h
    return data.real.pow(4).sum() / d


def run(n):
    rng = np.random.default_rng(n + 93)
    a = rng.normal(size=(2**n, 2)) + 1j * rng.normal(size=(2**n, 2))
    v = cp.asarray(a / np.linalg.norm(a))
    rho = v @ v.T.conj()
    t = torch.from_dlpack(rho)
    values = {}
    methods = {
        "cuda": lambda: gpu.fourth_moment(rho, validate=False),
        "torch": lambda: reference(t),
    }
    for key, f in methods.items():
        values[key] = float(f())
    np.testing.assert_allclose(values["cuda"], values["torch"], rtol=1e-10, atol=1e-14)
    times = {key: [] for key in methods}
    for i in range(10):
        for key, f in list(methods.items())[:: (-1 if i % 2 else 1)]:
            torch.cuda.synchronize()
            start = time.perf_counter()
            result = f()
            torch.cuda.synchronize()
            times[key].append(1000 * (time.perf_counter() - start))
            del result
    print(json.dumps(dict(n=n, values=values, ms=times)), flush=True)


if __name__ == "__main__":
    for n in (8, 10, 12, 13, 14):
        run(n)
