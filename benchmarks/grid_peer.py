"""Run the same four-colour local splitting as tebd_2d with quimb."""

import sys
import time

import numpy as np
import quimb
import quimb.tensor as qtn

n, cap, steps = map(int, sys.argv[1:])
print(quimb.__version__, file=sys.stderr)
data = {(i, j): np.eye(2, dtype=complex)[(i + j) % 2] for i in range(n) for j in range(n)}
print("side,cap,steps,rep,seconds,bond,real,imag")
for rep in range(4):
    start = time.perf_counter()
    state = qtn.PEPS.product_state(data)
    for _ in range(steps):
        for c in (0, 1, 2, 3, 2, 1, 0):
            t = 0.05 if c == 3 else 0.025
            p = np.exp(-0.25j * t)
            a, b = np.cos(t / 2) / p, -1j * np.sin(t / 2) / p
            gate = np.array([[p, 0, 0, 0], [0, a, b, 0], [0, b, a, 0], [0, 0, 0, p]])
            for i in range(n):
                for j in range(n):
                    if (i if c >= 2 else j) % 2 != c % 2:
                        continue
                    k, l = (i + 1, j) if c >= 2 else (i, j + 1)
                    if max(k, l) < n:
                        state.gate_(
                            gate,
                            ((i, j), (k, l)),
                            contract="reduce-split",
                            absorb="both",
                            max_bond=cap,
                            cutoff=1e-12,
                            cutoff_mode="rsum2",
                        )
    elapsed = time.perf_counter() - start
    if rep == 3 and n <= 8:
        z = state.isel({state.site_ind(i, j): (i + j) % 2 for i, j in data}).contract(
            all, optimize="greedy"
        )
    else:
        z = complex(float("nan"), float("nan"))
    print(n, cap, steps, rep, elapsed, state.max_bond(), z.real, z.imag, sep=",", flush=True)
