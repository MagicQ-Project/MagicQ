"""Gauge-fixed exact transfer in the original S4 permutation coordinates."""

import numpy as np
from itertools import permutations
import sys


def pcycle(p):
    s = set(range(4))
    a = []
    while s:
        i = s.pop()
        j = p[i]
        n = 1
        while j != i:
            n += 1
            s.remove(j)
            j = p[j]
        a.append(n)
    return sorted(a)


s4 = list(permutations(range(4)))
mul = np.array([[s4.index(tuple(q[j] for j in p)) for p in s4] for q in s4])
g = np.array([[2 ** len(pcycle([q.index(a) for a in p])) for p in s4] for q in s4], float)
w = np.array(
    [2 ** (len(pcycle(p)) - 1) * (4 if all(a % 2 == 0 for a in pcycle(p)) else 1) for p in s4],
    float,
)
h = np.einsum("ab,ai,aj->ijb", np.linalg.inv(g * g), g, g)


def score(m, even):
    # Restore all 24 images of the fixed leading permutation at readout.
    powers = [2] * (m - 1) + [1] if even else [2] * (m - 1)
    out = np.zeros((24,) * len(powers))
    for i, p in enumerate(mul):
        y = w[i] if even else w[i] ** 2
        for e in powers:
            y = np.multiply.outer(y, w[p] ** e)
        out += y
    return out


def right(c, i):
    # ...ab... → ...ax... with x on bond (a,b).
    y = np.moveaxis(c, (i - 1, i), (0, 1))
    z = y.reshape(24, 24, -1)
    out = h.transpose(0, 2, 1) @ z
    return np.moveaxis(out.reshape(y.shape), (0, 1), (i - 1, i))


def even(c):
    # ...ab... → ...xb...
    y = h[0].T.reshape(24, 24, *([1] * (c.ndim - 1))) * c[None]
    for i in range(1, y.ndim - 1):
        y = np.swapaxes(right(np.swapaxes(y, i, i + 1), i + 1), i, i + 1)
    return y


def odd(d):
    for i in range(d.ndim - 1, 0, -1):
        d = right(d, i)
    y = (h[0].T @ d.reshape(24, -1)).reshape(d.shape)
    # Use common left multiplication to fix the new first permutation to identity.
    z = np.zeros_like(y[0])
    for i, p in enumerate(mul):
        z += y[i][np.ix_(*([p] * z.ndim))]
    return z


def calc(n, tmax):
    if n not in (4, 6, 8, 10):
        raise ValueError("Use even N between 4 and 10 for this dense transfer.")
    m = n // 2
    # Odd layers have m permutation labels. Even ones have m+1 including both ends.
    so, se = score(m, False), score(m, True)
    c = np.full((24,) * (m - 1), 840.0 ** (-m))
    for t in range(1, tmax + 1):
        if t > 1:
            c = odd(c) if t % 2 else even(c)
        z = np.vdot(c, so if t % 2 else se)
        print(n, t, -np.log(z), np.log((2**n + 3) / 4) + np.log(z), flush=True)


if __name__ == "__main__":
    for n in map(int, sys.argv[1:]):
        calc(n, 20)
