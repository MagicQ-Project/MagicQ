"""Reconstruct the first held-out sample with dense matrices and HiGHS.

This independent check uses NumPy and SciPy only. It propagates the exact
light cone of one observable at a time, without using MPOs or grouping sites.
"""

import argparse
import csv
from pathlib import Path

import numpy as np

from independent_check import H, channel_map, cnot, robustness, tensor


def gates(n, seed):
    rng = np.random.Generator(np.random.PCG64(seed))
    for t in range(4):
        local = []
        for _ in range(n):
            angle = (2 * int(rng.integers(2)) - 1) * np.pi / 4
            rz = np.diag(np.exp(1j * angle * np.array([-0.5, 0.5])))
            local.append(H @ rz if rng.integers(2) else rz)
        bonds = {j: int(rng.integers(2)) for j in range(t % 2, n - 1, 2)}
        yield local, bonds


def marginal(rho, left, right):
    l, r = 2**left, 2**right
    d = len(rho) // (l * r)
    return np.einsum("iajibj->ab", rho.reshape(r, d, l, r, d, l))


def prepare(local, bonds, lo, hi, start, stop):
    # The first layer on a product input gives a product of pairs and
    # unpaired endpoints. Trace away the two exterior sites immediately.
    factors = []
    i = lo
    while i < hi:
        psi = local[i].sum(axis=1) / np.sqrt(2)
        end = i + 1
        if i in bonds:
            orientation = bonds[i]
            psi = np.kron(local[i + 1].sum(axis=1) / np.sqrt(2), psi)
            psi = psi[cnot(2, orientation, 1 - orientation)]
            end += 1
        factors.append(marginal(np.outer(psi, psi.conj()), max(0, start - i), max(0, end - stop)))
        i = end
    return tensor(factors)


def reconstruct(layers, i, length):
    # Each bond touches at most one endpoint. First find the minimum
    # support immediately before every layer by following the bonds back.
    windows = [(i, i + length)]
    for _, bonds in reversed(layers):
        a, b = windows[-1]
        windows.append((a - int(a - 1 in bonds), b + int(b - 1 in bonds)))
    windows.reverse()
    clean = prepare(*layers[0], *windows[0], *windows[1])
    width = windows[1][1] - windows[1][0]
    real = channel_map(clean, width, 0.09, "dephase")
    for t, (local, bonds) in enumerate(layers[1:], start=1):
        lo, hi = windows[t]
        a, b = windows[t + 1]
        width = hi - lo
        u = tensor(local[lo:hi])
        for site in range(lo, hi):
            if site in bonds:
                direction = bonds[site]
                u = u[cnot(width, site - lo + direction, site - lo + 1 - direction)]
        clean = marginal(u @ clean @ u.conj().T, a - lo, hi - b)
        real = marginal(u @ real @ u.conj().T, a - lo, hi - b)
        real = channel_map(real, b - a, 0.09, "dephase")
    return clean, real


def check(directory):
    with (directory / "summary.csv").open() as f:
        fits = {row["schedule"]: float(row["terminal_p"]) for row in csv.DictReader(f)}
    with (directory / "robustness.csv").open() as f:
        rows = list(csv.DictReader(f))
    seed = min(int(r["seed"]) for r in rows)
    layers = list(gates(int(rows[0]["n"]), seed))
    errors = []
    for row in rows:
        if int(row["seed"]) != seed:
            continue
        length = int(row["length"])
        clean, real = reconstruct(layers, int(row["start"]), length)
        blocks = {"interleaved": real}
        for name, p in fits.items():
            blocks[name] = channel_map(clean, length, p, "dephase")
        for name, block in blocks.items():
            errors.append(abs(robustness(block, length) - float(row[name])))
    print("seed", seed)
    print("robustness", len(errors), max(errors))
    if len(errors) != 576 or max(errors) > 1e-7:
        raise RuntimeError("incomplete or discrepant robustness sample")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    check(parser.parse_args().directory)
