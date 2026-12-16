"""Check the CUDA implementation against the CPU reference and DLPack producers."""

import os
import sys
from pathlib import Path
import numpy as np
import magicq as mq

if (Path(__file__).resolve().parents[1] / "python/magicq/_paired.cu").exists():
    mq.__path__.insert(0, str(Path(__file__).resolve().parents[1] / "python/magicq"))
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
import cupy as cp
from magicq import gpu


def run():
    rng = np.random.default_rng(247)
    worst = 0
    for n in [1, 2, 5, 6, 7, 9, 11, 12, 13, 14]:
        d = 2**n
        v = rng.standard_normal(d) + 1j * rng.standard_normal(d)
        v /= np.linalg.norm(v)
        for mixed in (False, True) if n <= 9 else (False,):
            a = (np.outer(v, v.conj()) * 0.7 + np.eye(d) * 0.3 / d) if mixed else v
            ref = mq.moments(a, threads=4)
            for batch in [False, True] if n <= 9 else [False]:
                arr = cp.asarray(np.stack([a, a.conj()]) if batch else a)
                r = gpu.moments(
                    arr,
                    kind=("density" if mixed else "state") if batch else None,
                    workspace_bytes=2**24,
                )
                for key in [
                    "purity",
                    "fourth_moment",
                    "witness2",
                    "sre2",
                    "weight_second",
                    "weight_fourth",
                ]:
                    err = float(np.max(np.abs(getattr(r, key).get() - np.array(getattr(ref, key)))))
                    assert err < 1e-10, (n, key, err)
                    worst = max(worst, err)
        print("checked", n, worst, flush=True)
    for bad in [
        cp.diag(cp.array([1.1, -0.1], dtype=cp.complex128)),
        cp.array([[1, 1], [0, 0]], dtype=cp.complex128),
    ]:
        try:
            gpu.moments(bad)
        except ValueError:
            continue
        raise AssertionError("invalid density accepted")
    for name in sys.argv[1:]:
        if name == "torch":
            import torch

            v2 = torch.tensor(v, device="cuda")
        elif name == "jax":
            import jax

            jax.config.update("jax_enable_x64", True)
            v2 = jax.device_put(v)
        else:
            raise ValueError(name)
        r2 = gpu.moments(v2)
        assert abs(float(r2.witness2) - ref.witness2) < 1e-10
        print(name, "passed", flush=True)


if __name__ == "__main__":
    run()
