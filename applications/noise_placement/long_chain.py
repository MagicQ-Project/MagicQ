"""Depth-four connected chains with adjacent CNOT gates and dephasing."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import magicq as mq
import simulate as sim

SIZES = (128, 256, 1024)
P = 0.09
T = 4
CNOT = np.eye(4)[[0, 3, 2, 1]]
MAX_LENGTH = 6
SAMPLE = 16
CHANNEL = "dephase"
NTRAIN = 16
NTEST = 32
PATHS = ("interleaved", "cumulative", "calibrated")


def cnot(sites, control, target):
    # Each new virtual index is the control's row + 2 * column. The target
    # flips ket and bra independently, i.e. XOR on the physical index.
    for q in (control, target):
        a = sites[q]
        l, _, r = a.shape
        if q == control:
            b = np.zeros((4, l, 4, r), complex)
            for i in range(4):
                b[i, :, i, :] = a[:, i, :]
        else:
            b = a[:, np.bitwise_xor.outer(np.arange(4), np.arange(4)), :].transpose(1, 0, 2, 3)
        if q < max(control, target):
            sites[q] = b.transpose(1, 2, 0, 3).reshape(l, 4, 4 * r)
        else:
            sites[q] = b.reshape(4 * l, 4, r)


def as_mpo(sites):
    # Positivity follows from preparing a product of |+><+|, unitary
    # conjugation and local dephasing. No SVD or bond truncation is used.
    return mq.MPO.from_verified_tensors([np.ascontiguousarray(a) for a in sites])


def evolve(n, seed, width=128):
    # A layer has disjoint nearest-neighbour gates. Backwards through four
    # layers, a reduced interval can grow by at most four sites on each side.
    # Generate gates on the whole chain before restricting to these slabs.
    sim.N = n
    sim.DEPTHS = (T,)
    layers = []
    for layer in sim.layers(seed):
        gates = [[] for _ in range(n)]
        for order, g in enumerate(layer.gates()):
            sites = g.sites()
            gates[min(sites)].append((order, sites, g.matrix()))
        layers.append(gates)
    ideal, noisy = [], []
    for first in range(0, n, width):
        stop = min(n, first + width)
        left = max(0, first - T)
        right = min(n, stop + MAX_LENGTH - 1 + T)
        base = [np.full((1, 4, 1), 0.5, complex) for _ in range(right - left)]
        real = [a.copy() for a in base]
        for gates in layers:
            ordered = sorted(item for batch in gates[left:right] for item in batch)
            for _, sites, matrix in ordered:
                if max(sites) >= right:
                    continue
                if len(sites) == 1:
                    i = sites[0] - left
                    transfer = np.kron(matrix.conj(), matrix)
                    base[i] = transfer @ base[i]
                    real[i] = transfer @ real[i]
                else:
                    c, t = (i - left for i in sites)
                    sim.check(
                        abs(c - t) == 1 and np.array_equal(matrix, CNOT), "expected nearest CNOT"
                    )
                    cnot(base, c, t)
                    cnot(real, c, t)
            for a in real:
                a[:, 1:3, :] *= 1 - P
        key = (left, first - left, stop - left)
        ideal.append((as_mpo(base), *key))
        noisy.append((as_mpo(real), *key))
    return ideal, noisy


def terminal(slabs, p):
    return [(sim.noisy(state.copy(), CHANNEL, p), left, lo, hi) for state, left, lo, hi in slabs]


def pair_purity(slabs, p=0.0):
    values = []
    for state, _, lo, hi in terminal(slabs, p):
        r = mq.interval_moments(state, max_length=2, start=lo, stop=hi)
        values.extend(r.purity[r.stop - r.start == 2])
    return np.mean(values)


def training(job):
    n, seed = job
    ideal, noisy = evolve(n, seed)
    a, b, c = [pair_purity(ideal, 1 - math.sqrt(x)) for x in (0, 0.5, 1)]
    quadratic = 2 * (a + c - 2 * b)
    linear = c - a - quadratic
    sim.check(min(linear, quadratic) > -1e-10, "invalid purity polynomial")
    return n, seed, a, linear, quadratic, pair_purity(noisy)


def calibrate(rows):
    a, b, c, target = np.mean([r[2:6] for r in rows], axis=0)
    left, right = 0.0, 1.0
    for _ in range(55):
        x = (left + right) / 2
        if a + x * (b + c * x) < target:
            left = x
        else:
            right = x
    sim.check(abs(a + x * (b + c * x) - target) < 1e-11, "no purity solution")
    return 1 - math.sqrt(x), target


@lru_cache(maxsize=None)
def entries(length):
    # Site zero is least significant in a dense matrix. Each density MPO
    # leg indexes (row_bit + 2 * column_bit), with the first site outermost.
    basis = np.arange(2**length)
    digit = sum(((basis >> j) & 1) * 4 ** (length - 1 - j) for j in range(length))
    return digit[:, None] + 2 * digit[None, :]


def windows(slabs, keys):
    result = {}
    for state, left, lo, hi in slabs:
        selected = [(i - left, length) for i, length in keys if lo <= i - left < hi]
        for (i, length), block in zip(selected, local_windows(state, selected)):
            result[left + i, length] = block
    return (result[key] for key in keys)


def local_windows(m, keys):
    tensors = m.tensors()
    left = [np.ones(1)]
    right = [None] * len(tensors) + [np.ones(1)]
    for a in tensors:
        left.append(left[-1] @ (a[:, 0, :] + a[:, 3, :]))
    for i in reversed(range(len(tensors))):
        a = tensors[i]
        right[i] = (a[:, 0, :] + a[:, 3, :]) @ right[i + 1]
    for i, length in keys:
        x = left[i][None, :]
        for a in tensors[i : i + length]:
            x = (x @ a.reshape(a.shape[0], -1)).reshape(-1, a.shape[-1])
        matrix = (x @ right[i + length])[entries(length)]
        yield mq.Density.from_matrix(np.ascontiguousarray(matrix))


def paths(ideal, real, p):
    return real, terminal(ideal, 1 - (1 - P) ** T), terminal(ideal, p)


def maps(slabs):
    return np.concatenate([local_map(state, lo, hi) for state, _, lo, hi in slabs])


def local_map(state, lo, hi):
    mm = mq.interval_moments(state, max_length=min(MAX_LENGTH, state.qubits()), start=lo, stop=hi)
    proj = mq.interval_projection(
        state, max_length=min(MAX_LENGTH, state.qubits()), start=lo, stop=hi
    )
    sim.check(
        np.array_equal(proj.start, mm.start) and np.array_equal(proj.stop, mm.stop),
        "interval order mismatch",
    )
    return np.stack(
        [mm.purity, mm.fourth_moment, mm.witness2, proj.probability, proj.margin], axis=1
    )


def reference(seed, n):
    ideal, real = evolve(n, seed, width=3)
    keys = [(i, length) for i in range(n) for length in range(1, min(MAX_LENGTH, n - i) + 1)]
    rows = []
    _, clean, dense = next(sim.trajectories(seed, CHANNEL, P))
    for path, state, d in zip(
        PATHS,
        paths(ideal, real, 0.38),
        (
            dense,
            sim.noisy(clean.copy(), CHANNEL, 1 - (1 - P) ** T),
            sim.noisy(clean, CHANNEL, 0.38),
        ),
    ):
        results = maps(state)
        matrix_error = moment_error = 0.0
        for (i, length), block, row in zip(keys, windows(state, keys), results):
            ref = d.reduced(list(range(i, i + length)))
            m = mq.moments(ref)
            matrix_error = max(matrix_error, np.max(abs(block.elements() - ref.elements())))
            expected = np.array(
                [m.purity, m.fourth_moment, m.witness2, *sim.project(ref.elements())]
            )
            moment_error = max(moment_error, np.max(abs(row - expected)))
        sim.check(max(matrix_error, moment_error) < 1e-9, "MPO differs from dense chain")
        rows.append((n, seed, path, len(keys), matrix_error, moment_error))
    return rows


def classify(r, s):
    if 1 + 1e-10 < r <= 1 + 1e-6 or 1 + 1e-10 < s <= 1 + 1e-6:
        return "unresolved"
    if r > 1 + 1e-6 and s <= 1 + 1e-10:
        return "interleaved_only"
    if s > 1 + 1e-6 and r <= 1 + 1e-10:
        return "terminal_only"
    return "same"


def assess(job):
    n, seed, p, verify = job
    ideal, real = evolve(n, seed)
    rng = np.random.Generator(np.random.PCG64(seed + 1_000_000))
    keys = [
        (int(i), length)
        for length in (1, 2, 3)
        for i in rng.choice(n - length + 1, size=SAMPLE, replace=False)
    ]
    # A common sample of left endpoints for each schedule.
    arrays = []
    roms = []
    sampled_error = 0.0
    for state in paths(ideal, real, p):
        values = maps(state)
        arrays.append(values)
        robust = []
        for (i, length), block in zip(keys, windows(state, keys)):
            offset = max(0, i - (n - MAX_LENGTH + 1))
            index = i * MAX_LENGTH - offset * (offset + 1) // 2 + length - 1
            metric = mq.moments(block)
            direct = [
                metric.purity,
                metric.fourth_moment,
                metric.witness2,
                *sim.project(block.elements()),
            ]
            sampled_error = max(sampled_error, np.max(abs(values[index] - direct)))
            robust.append(mq.robustness(block))
        roms.append(robust)
    sim.check(sampled_error < 1e-9, "local and MPO results disagree")
    convergence = None
    if verify:
        clean, ref = evolve(n, seed, width=61)
        convergence = max(
            np.max(abs(maps(state) - values)) for state, values in zip(paths(clean, ref, p), arrays)
        )
        sim.check(convergence < 1e-9, "slab width sensitivity")
    lengths = np.array(
        [length for i in range(n) for length in range(1, min(MAX_LENGTH, n - i) + 1)]
    )
    raw = [(n, seed, i, length, *r) for (i, length), r in zip(keys, zip(*roms))]
    stats = []
    for j in (1, 2):
        x, y = arrays[0], arrays[j]
        labels = [classify(a, b) for a, b in zip(roms[0], roms[j])]
        stats.append(
            (
                n,
                seed,
                PATHS[j],
                len(keys),
                labels.count("interleaved_only"),
                labels.count("terminal_only"),
                labels.count("unresolved"),
                len(lengths),
                np.mean((y[:, 0] - x[:, 0])[lengths == 2]),
                np.mean(abs(y[:, 2] - x[:, 2])[lengths > 3]),
                np.mean(x[lengths > 3, 4] > 1e-8),
                sampled_error,
                convergence,
            )
        )
    return stats, raw


def main(out, workers):
    out.mkdir(exist_ok=True, parents=True)
    dense = [row for n in (8, 10) for seed in (78000, 78001) for row in reference(seed, n)]
    sim.write_csv(
        out / "dense_check.csv",
        ("n", "seed", "path", "count", "matrix_error", "map_error"),
        dense,
    )
    print("Dense reference passed", flush=True)
    summary = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for j, n in enumerate(SIZES):
            start = 70000 + 1000 * j
            training_data = list(pool.map(training, [(n, start + i) for i in range(NTRAIN)]))
            p, target = calibrate(training_data)
            print("Calibration", n, p, target, flush=True)
            sim.write_csv(
                out / f"training_{n}.csv",
                ("n", "seed", "constant", "linear", "quadratic", "target"),
                training_data,
            )
            jobs = [(n, start + 100 + i, p, i == 0) for i in range(NTEST)]
            batches = list(pool.map(assess, jobs))
            stats = [r for batch, _ in batches for r in batch]
            raw = [r for _, batch in batches for r in batch]
            sim.write_csv(
                out / f"per_circuit_{n}.csv",
                (
                    "n",
                    "seed",
                    "schedule",
                    "sampled",
                    "interleaved_only",
                    "terminal_only",
                    "unresolved",
                    "windows",
                    "purity_difference",
                    "witness_mae_4_6",
                    "projection_positive_4_6",
                    "sampled_error",
                    "slab_drift",
                ),
                stats,
            )
            sim.write_csv(
                out / f"robustness_{n}.csv", ("n", "seed", "start", "length", *PATHS), raw
            )
            indices = np.random.default_rng(58113).integers(NTEST, size=(5000, NTEST))
            for method in PATHS[1:]:
                records = [r for r in stats if r[2] == method]
                rates = np.array([(r[4] + r[5]) / r[3] for r in records])
                avg = np.mean([r[3:11] for r in records], axis=0)
                ci = np.percentile(rates[indices].mean(axis=1), (2.5, 97.5))
                row = (
                    n,
                    method,
                    p if method == "calibrated" else 1 - (1 - P) ** T,
                    target,
                    *[int(sum(r[k] for r in records)) for k in (3, 4, 5, 6, 7)],
                    *avg[5:],
                    rates.mean(),
                    *ci,
                )
                summary.append(row)
                print(n, method, rates.mean(), ci, flush=True)
            sim.write_csv(
                out / "summary.csv",
                (
                    "n",
                    "schedule",
                    "terminal_p",
                    "training_target",
                    "sampled",
                    "interleaved_only",
                    "terminal_only",
                    "unresolved",
                    "windows",
                    "purity_difference",
                    "witness_mae_4_6",
                    "projection_positive_4_6",
                    "flip_rate",
                    "lower",
                    "upper",
                ),
                summary,
            )
    record = {
        "magicq": mq.__version__,
        "numpy": np.__version__,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "simulate_sha256": hashlib.sha256(Path(sim.__file__).read_bytes()).hexdigest(),
    }
    (out / "environment.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    main(args.output, args.workers)
