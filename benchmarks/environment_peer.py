"""Normalized central Z, same site tensors as the C++ contraction."""

import sys
import time
import numpy as np
import quimb
import quimb.tensor as qt

n, d, steps, chi = map(int, sys.argv[1:5])


def load(f):
    shape = np.fromfile(f, dtype="<u8", count=5).astype(int)
    return np.fromfile(f, dtype="<c16", count=int(shape.prod())).reshape(shape).squeeze()


with open(sys.argv[5], "rb") as f:
    arr = [[load(f) for j in range(n)] for i in range(n)]
# quimb's first coordinate increases upwards.
p = qt.PEPS(arr[::-1], shape="uldrp")
print(quimb.__version__, file=sys.stderr)
print("side,d,steps,chi,rep,z,seconds")
for k in range(4):
    t = time.perf_counter()
    kw = dict(
        max_bond=chi,
        cutoff=1e-12,
        compress_opts=dict(cutoff_mode="rsum2"),
        sequence=["xmax"],
        final_contract_opts=dict(optimize="greedy"),
    )
    den = p.make_norm().contract_boundary(**kw)
    g = p.gate(np.diag([1.0, -1.0]), (n - 1 - n // 2, n // 2), contract=True)
    num = (p.H & g).view_as_(qt.TensorNetwork2D, like=p).contract_boundary(**kw)
    z = num / den
    print(n, d, steps, chi, k, z.real, time.perf_counter() - t, sep=",", flush=True)
