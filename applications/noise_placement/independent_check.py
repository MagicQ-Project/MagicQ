"""An independent NumPy + SciPy check for one held-out circuit.

Use direct matrix operations, enumerate stabilizer vectors by Clifford closure,
and optimize over their projectors using HiGHS. This file does not import MagicQ.
"""

import argparse
import csv
import gzip
import json
from collections import deque
from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csc_matrix

H = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
S = np.diag([1, 1j])


def tensor(matrices):
    result = 1.0
    for gate in reversed(matrices):
        result = np.kron(result, gate)
    return result


def cnot(n, control, target):
    k = np.arange(2**n)
    return k ^ (((k >> control) & 1) << target)


def coordinates(rho):
    i, j = np.triu_indices(len(rho), k=1)
    return np.concatenate((rho.diagonal().real, rho[i, j].real, rho[i, j].imag))


@lru_cache(maxsize=3)
def dictionary(n):
    generators = []
    identity = np.eye(2**n)
    for i in range(n):
        for g in (H, S):
            generators.append(tensor([g if i == j else np.eye(2) for j in range(n)]))
        for j in range(n):
            if i != j:
                generators.append(identity[cnot(n, i, j)])
    # Distinct rays are identified by projector entries, independent of phase.
    found = {}
    queue = deque([identity[0]])
    while queue:
        psi = queue.popleft()
        col = coordinates(np.outer(psi, psi.conj()))
        key = tuple(np.rint(2**n * col).astype(int))
        if key not in found:
            found[key] = col
            queue.extend(gate @ psi for gate in generators)
    if len(found) != {1: 6, 2: 60, 3: 1080}[n]:
        raise RuntimeError("Incomplete Clifford orbit")
    vertices = np.stack(list(found.values()), axis=1)
    return csc_matrix(np.column_stack((vertices, -vertices)))


def robustness(rho, n):
    columns = dictionary(n)
    result = linprog(
        np.ones(columns.shape[1]),
        A_eq=columns,
        b_eq=coordinates(rho),
        method="highs-ds",
        options={"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9},
    )
    if not result.success:
        raise RuntimeError(result.message)
    return result.fun


def realize(seed, n, depth):
    rng = np.random.Generator(np.random.PCG64(seed))
    for t in range(depth):
        gates = []
        for _ in range(n):
            theta = (2 * int(rng.integers(2)) - 1) * np.pi / 4
            rz = np.diag(np.exp(1j * theta * np.array([-0.5, 0.5])))
            gates.append(H @ rz if rng.integers(2) else rz)
        u = tensor(gates)
        for j in range(t % 2, n - 1, 2):
            shift = int(rng.integers(2))
            u = u[cnot(n, j + shift, j + 1 - shift)]
        yield u


def channel_map(rho, n, p, kind):
    # Direct Kraus mixture over I, X, Y, Z (or I, Z).
    k = np.arange(len(rho))
    for j in range(n):
        sign = 1 - 2 * ((k >> j) & 1)
        z = np.outer(sign, sign)
        if kind == "dephase":
            rho = (1 - p / 2) * rho + p / 2 * z * rho
        else:
            idx = k ^ (1 << j)
            rx = rho[np.ix_(idx, idx)]
            rho = (1 - 3 * p / 4) * rho + p / 4 * (rx + z * rx + z * rho)
    return rho


def check(directory):
    meta = json.loads((directory / "environment.json").read_text())
    seed = meta["held_out"][0]
    n = meta["n"]
    with (directory / "calibration.csv").open() as file:
        fits = {
            (x["channel"], float(x["p"]), int(x["depth"])): float(x["terminal_p"])
            for x in csv.DictReader(file)
        }
    ref = {}
    with gzip.open(directory / "intervals.csv.gz", "rt") as file:
        for x in csv.DictReader(file):
            if int(x["seed"]) == seed:
                key = (
                    x["channel"],
                    float(x["p"]),
                    int(x["depth"]),
                    x["path"],
                    int(x["start"]),
                    int(x["length"]),
                )
                ref[key] = x
    errors = {"purity": [], "robustness": [], "success": [], "margin": []}
    for kind, p in product(meta["channels"], meta["rates"]):
        real = clean = np.ones((2**n, 2**n)) / 2**n
        for t, unitary in enumerate(realize(seed, n, max(meta["depths"])), start=1):
            clean = unitary @ clean @ unitary.conj().T
            real = channel_map(unitary @ real @ unitary.conj().T, n, p, kind)
            if t not in meta["depths"]:
                continue
            paths = {
                "interleaved": real,
                "calibrated": channel_map(clean, n, fits[kind, p, t], kind),
                "cumulative": channel_map(clean, n, 1 - (1 - p) ** t, kind),
            }
            for path, state in paths.items():
                for i in range(n):
                    for length in range(1, n - i + 1):
                        dl, ds, dr = 2**i, 2**length, 2 ** (n - i - length)
                        block = np.einsum("iajibj->ab", state.reshape(dr, ds, dl, dr, ds, dl))
                        row = ref.pop((kind, p, t, path, i, length))
                        u, v = block[0, 0].real, block[-1, -1].real
                        z = block[0, -1]
                        values = dict(
                            purity=np.vdot(block, block).real,
                            success=u + v,
                            margin=abs(u - v) + 2 * (abs(z.real) + abs(z.imag)) - (u + v),
                        )
                        if length <= 3:
                            values["robustness"] = robustness(block, length)
                        for name, value in values.items():
                            errors[name].append(abs(value - float(row[name])))
    if ref:
        raise RuntimeError("unverified rows")
    print("seed", seed)
    for name, diff in errors.items():
        print(name, len(diff), max(diff))
        if max(diff) > (1e-7 if name == "robustness" else 1e-10):
            raise RuntimeError(f"{name} mismatch")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    check(parser.parse_args().directory)
