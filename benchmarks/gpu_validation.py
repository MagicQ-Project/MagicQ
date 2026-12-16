"""Large known-answer tests for paired FWHT, including chunk boundaries."""

from pathlib import Path
import numpy as np
import cupy as cp
import magicq as mq

mq.__path__.insert(0, str(Path(__file__).resolve().parents[1] / "python" / "magicq"))
from magicq import gpu


def check(n):
    # T on odd sites, |0> on even sites.
    v = np.array([1.0 + 0j])
    for i in range(n):
        v = np.kron(v, [1, 0] if i % 2 == 0 else np.array([1, np.exp(1j * np.pi / 4)]) / np.sqrt(2))
    buf = cp.asarray(v)
    exact = (n // 2) * np.log2(4 / 3)
    fast = float(gpu.sre2(buf, workspace_bytes=131 << 20))
    m = gpu.moments(buf)
    full = float(m.sre2)
    print(n, fast, full, exact, float(m.purity), flush=True)
    np.testing.assert_allclose([fast, full, float(m.purity)], [exact, exact, 1], rtol=0, atol=1e-10)


if __name__ == "__main__":
    for n in (12, 13, 15, 17, 18):
        check(n)
