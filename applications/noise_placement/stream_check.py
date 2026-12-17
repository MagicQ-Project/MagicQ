"""Check exact local cones independently, without MagicQ or matrix-product operators.

The first held-out circuit is the default. Add --all to repeat on every
test circuit. With no probes.csv, only robustness is checked.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

import cone_check as cc
from independent_check import coordinates, dictionary

PAULI = np.array([[[1, 0], [0, 1]], [[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
CHANNEL = 0.09


def before_second_bonds(layers, edges, noise):
    """A product of first-layer pairs, after second-layer rotations."""
    lo, hi = edges[0]
    first, last = edges[1]
    local, bonds = layers[0]
    second = layers[1][0]
    factors = []
    while lo < hi:
        end = lo + 1 + int(lo in bonds)
        a, b = max(first, lo), min(last, end)
        if a < b:
            pair = cc.prepare(local, bonds, lo, end, a, b)
            if noise:
                pair = cc.channel_map(pair, b - a, CHANNEL, "dephase")
            u = cc.tensor(second[a:b])
            factors.append(u @ pair @ u.conj().T)
        lo = end
    return factors


def shrink_pairs(layers, edges, noise):
    """Trace away exterior bits while applying the second CNOT layer."""
    lo, hi = edges[1]
    a, b = edges[2]
    bonds = layers[1][1]
    factors = before_second_bonds(layers, edges, noise)
    # Map output basis vectors to inputs by undoing the disjoint CNOTs.
    perm = np.arange(2 ** (hi - lo))
    for j in range(lo, hi - 1):
        if j in bonds:
            direction = bonds[j]
            perm = perm[cc.cnot(hi - lo, j - lo + direction, j - lo + 1 - direction)]
    output = np.zeros((2 ** (b - a), 2 ** (b - a)), complex)
    for left in range(2 ** (a - lo)):
        for right in range(2 ** (hi - b)):
            labels = left + (np.arange(len(output)) << (a - lo)) + (right << (b - lo))
            indices = perm[labels]
            product = np.ones_like(output)
            for pair in factors:
                u = indices % len(pair)
                product *= pair[np.ix_(u, u)]
                indices //= len(pair)
            output += product
    if noise:
        output = cc.channel_map(output, b - a, CHANNEL, "dephase")
    return output


def evolve_dense(rho, local, bonds, lo, hi, a, b, noise):
    """Apply single-site unitaries by rotating the rows and columns."""
    for transform in (local, [g.conj() for g in local]):
        for j, g in enumerate(transform):
            rho = (g @ rho.reshape(-1, 2, rho.shape[0] * (1 << j))).reshape(rho.shape)
        rho = np.ascontiguousarray(rho.T)
    perm = np.arange(len(rho))
    for j in range(lo, hi - 1):
        if j in bonds:
            d = bonds[j]
            perm = perm[cc.cnot(hi - lo, j - lo + d, j - lo + 1 - d)]
    reduced = cc.marginal(rho[np.ix_(perm, perm)], a - lo, hi - b)
    return cc.channel_map(reduced, b - a, CHANNEL, "dephase") if noise else reduced


def reconstruct(layers, start, length):
    """Find the exact causal support of one interval at each time."""
    edges = [(start, start + length)]
    for _, bonds in reversed(layers):
        a, b = edges[-1]
        edges.append((a - int(a - 1 in bonds), b + int(b - 1 in bonds)))
    edges.reverse()
    out = []
    for noise in (False, True):
        rho = shrink_pairs(layers, edges, noise)
        for t in (2, 3):
            lo, hi = edges[t]
            local, bonds = layers[t]
            rho = evolve_dense(rho, local[lo:hi], bonds, lo, hi, *edges[t + 1], noise)
        out.append(rho)
    return out


def moments(block, k):
    """Compute Pauli coefficients by a direct product-basis rotation."""
    axes = [i for j in range(k) for i in (j, k + j)]
    coeff = block.reshape((2,) * (2 * k)).transpose(axes).reshape((4,) * k)
    for _ in range(k):
        coeff = np.tensordot(coeff, PAULI.conj().reshape(4, 4), axes=([0], [1]))
    if np.max(abs(coeff.imag)) > 1e-10 or abs(coeff.flat[0] - 1) > 1e-10:
        raise RuntimeError("not Hermitian or not normalized")
    purity = np.vdot(block, block).real
    fourth = np.sum(coeff.real**4) / (2**k)
    witness = 3 * np.log2(purity) - np.log2(fourth)
    u, v = block[0, 0].real, block[-1, -1].real
    z = block[0, -1]
    margin = abs(u - v) + 2 * (abs(z.real) + abs(z.imag)) - (u + v)
    return np.array([purity, fourth, witness, u + v, margin])


def solve(block, length):
    basis = dictionary(length)
    result = linprog(
        np.ones(basis.shape[1]),
        A_eq=basis,
        b_eq=coordinates(block),
        method="highs-ds",
        options={"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10},
    )
    if not result.success:
        raise RuntimeError(result.message)
    return result.fun


def read(directory, stem):
    with (directory / (stem + ".csv")).open() as f:
        return list(csv.DictReader(f))


def check_seed(job):
    seed, n, short, probes, rates = job
    layers = list(cc.gates(n, seed))
    long = {
        (int(r["start"]), int(r["length"]), r["schedule"]): r
        for r in probes
        if int(r["seed"]) == seed
    }
    errors = []
    disagreements = 0
    free_count = 0
    direct = []
    for row in short:
        i, k = int(row["start"]), int(row["length"])
        clean, real = cc.reconstruct(layers, i, k)
        paths = {"interleaved": real}
        paths.update({name: cc.channel_map(clean, k, p, "dephase") for name, p in rates.items()})
        for name, rho in paths.items():
            expected = float(row[name])
            value = solve(rho, k)
            errors.append(abs(value - expected))
            disagreements += int((expected > 1 + 1e-6) != (value > 1 + 1e-6))
            free_count += int((expected <= 1 + 1e-10) != (value <= 1 + 1e-10))
    for i, k in sorted(set((i, k) for i, k, _ in long)):
        clean, real = reconstruct(layers, i, k)
        paths = {"interleaved": real}
        paths.update({name: cc.channel_map(clean, k, p, "dephase") for name, p in rates.items()})
        for name, rho in paths.items():
            row = long[i, k, name]
            expected = [
                float(row[key]) for key in ("purity", "fourth", "witness2", "success", "margin")
            ]
            direct.append(np.max(abs(moments(rho, k) - expected)))

    return (
        seed,
        len(errors),
        max(errors),
        disagreements,
        free_count,
        len(direct),
        max(direct, default=0.0),
    )


def verify(directory, all_seeds, workers):
    rates = {row["schedule"]: float(row["terminal_p"]) for row in read(directory, "summary")}
    raw = read(directory, "robustness")
    probes = read(directory, "probes") if (directory / "probes.csv").exists() else []
    seeds = sorted(set(int(r["seed"]) for r in raw))
    n = int(raw[0]["n"])
    if not all_seeds:
        seeds = seeds[:1]
    if n not in (8192, 65536):
        raise ValueError("Expected the 8,192- or 65,536-site study")
    if n == 65536 and not probes:
        raise ValueError("Missing length 4–6 probes")
    if all_seeds and len(seeds) != (16 if n == 8192 else 32):
        raise ValueError("Missing test seeds")
    jobs = [
        (
            seed,
            n,
            [r for r in raw if int(r["seed"]) == seed],
            [r for r in probes if int(r["seed"]) == seed],
            rates,
        )
        for seed in seeds
    ]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for result in pool.map(check_seed, jobs):
            print(*result, flush=True)
            _, count, lp_error, magic, free, observed, delta = result
            if (
                count != 576
                or lp_error > 1e-7
                or magic
                or free
                or (probes and (observed != 45 or delta > 1e-9))
            ):
                raise RuntimeError("independent check failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    print(
        "seed lp_count max_lp_error magic_disagreements free_disagreements probes max_probe_error"
    )
    verify(args.directory, args.all, args.workers)
