"""Stream depth-four causal regions on 65,536 sites.

The longest interval has six sites. Only a small group of intervals and
their exact backward light cones are in memory at any time.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import magicq as mq
import numpy as np

import long_chain as lc
import simulate as sim

N = 65536
TRAIN = range(74000, 74016)
TEST = range(74100, 74132)
WIDTH = 128
SAMPLE = 64
PROBES = 5
CUMULATIVE = 1 - (1 - lc.P) ** lc.T


def transfers():
    """Four possible one-site channels, with ket as the low bit."""
    out = []
    for sign in (-1, 1):
        rz = mq.Circuit(1).rz(0, sign * np.pi / 4).gates()[0].matrix()
        h = mq.Circuit(1).h(0).gates()[0].matrix()
        for g in (rz, h @ rz):
            out.append(np.kron(g.conj(), g))
    return out


GATES = transfers()


def layers(n, seed):
    """Draw the same circuit as simulate.layers in vectorized form."""
    rng = np.random.Generator(np.random.PCG64(seed))
    result = []
    for t in range(lc.T):
        choices = rng.integers(2, size=(n, 2))
        local = (2 * choices[:, 0] + choices[:, 1]).astype(np.uint8)
        first = t % 2
        directions = rng.integers(2, size=len(range(first, n - 1, 2))).astype(np.uint8)
        result.append((local, first, directions))
    return result


def regions(n, seed, width):
    layers_for_seed = layers(n, seed)
    for first in range(0, n, width):
        stop = min(n, first + width)
        left = max(0, first - lc.T)
        right = min(n, stop + lc.MAX_LENGTH - 1 + lc.T)
        base = [np.full((1, 4, 1), 0.5, complex) for _ in range(right - left)]
        noisy = [a.copy() for a in base]
        for local, parity, directions in layers_for_seed:
            for i, choice in enumerate(local[left:right]):
                u = GATES[choice]
                base[i] = u @ base[i]
                noisy[i] = u @ noisy[i]
            for j in range(left + ((parity - left) % 2), right - 1, 2):
                d = int(directions[(j - parity) // 2])
                c, t = j - left + d, j - left + 1 - d
                lc.cnot(base, c, t)
                lc.cnot(noisy, c, t)
            for a in noisy:
                a[:, 1:3, :] *= 1 - lc.P
        yield lc.as_mpo(base), lc.as_mpo(noisy), left, first - left, stop - left


def verify(seed):
    """Check all three paths against the scalar generator and dense evolution."""
    errors = []
    n = 10
    sim.N = n
    sim.DEPTHS = (lc.T,)
    _, ideal, noisy = next(sim.trajectories(seed, lc.CHANNEL, lc.P))
    terminal = sim.noisy(ideal.copy(), lc.CHANNEL, 0.38)
    cumulative = sim.noisy(ideal, lc.CHANNEL, CUMULATIVE)
    dense = (noisy, cumulative, terminal)
    for clean, real, left, lo, hi in regions(n, seed, 3):
        for path, oracle in zip(
            lc.paths([(clean, left, lo, hi)], [(real, left, lo, hi)], 0.38), dense
        ):
            keys = [
                (i, length)
                for i in range(lo + left, hi + left)
                for length in range(1, min(lc.MAX_LENGTH, n - i) + 1)
            ]
            for (i, length), block in zip(keys, lc.windows(path, keys)):
                ref = oracle.reduced(list(range(i, i + length)))
                errors.append(np.max(np.abs(ref.elements() - block.elements())))
    sim.check(len(errors) == 135 and max(errors) < 1e-10, "dense check failed")
    return seed, len(errors), max(errors)


def training(seed):
    sums = np.zeros(4)
    count = 0
    for clean, real, left, lo, hi in regions(N, seed, WIDTH):
        ideal = [(clean, left, lo, hi)]
        noisy = [(real, left, lo, hi)]
        size = min(hi, clean.qubits() - 1) - lo
        vals = [lc.pair_purity(ideal, 1 - np.sqrt(x)) for x in (0, 0.5, 1)]
        sums += size * np.array([*vals, lc.pair_purity(noisy)])
        count += size
    sim.check(count == N - 1, "pair count")
    a, b, c, target = sums / count
    quadratic = 2 * (a + c - 2 * b)
    linear = c - a - quadratic
    sim.check(min(linear, quadratic) > -1e-10, "invalid calibration polynomial")
    return N, seed, a, linear, quadratic, target


def sample_keys(seed):
    short = np.random.Generator(np.random.PCG64(seed + 1_000_000))
    long = np.random.Generator(np.random.PCG64(seed + 2_000_000))
    return [
        (int(i), length)
        for length in range(1, 7)
        for i in (short if length <= 3 else long).choice(
            N - length + 1, size=SAMPLE if length <= 3 else PROBES, replace=False
        )
    ]


def schedule_maps(clean, real, left, lo, hi, p):
    for state in lc.paths([(clean, left, lo, hi)], [(real, left, lo, hi)], p):
        yield state[0][0], lc.maps(state)


def assess(job):
    seed, p = job
    keys = sample_keys(seed)
    direct_error = 0.0
    compare = seed == TEST.start
    retained = []
    samples = []
    robust = []
    row_count = 0
    totals = np.zeros((2, 3))
    for clean, real, left, lo, hi in regions(N, seed, WIDTH):
        first, stop = left + lo, left + hi
        selected = [(i - left, length) for i, length in keys if first <= i < stop]
        # Only the last five starts on the physical chain have fewer than
        # six lengths. Offset indices account for this ragged final group.
        lengths = np.tile(np.arange(1, 7), hi - lo)
        if stop == N:
            lengths = lengths.reshape(-1, 6)
            lengths = lengths[lengths <= np.arange(hi - lo, 0, -1)[:, None]]
        row_count += len(lengths)
        maps = []
        values = []
        for path, (state, rows) in zip(lc.PATHS, schedule_maps(clean, real, left, lo, hi, p)):
            sim.check(len(rows) == len(lengths), "interval count mismatch")
            maps.append(rows)
            lp = []
            for (i, length), block in zip(selected, lc.local_windows(state, selected)):
                a = i + left
                offset = max(0, a - (N - lc.MAX_LENGTH + 1))
                index = (i - lo) * lc.MAX_LENGTH - offset * (offset + 1) // 2 + length - 1
                metric = mq.moments(block)
                direct = [
                    metric.purity,
                    metric.fourth_moment,
                    metric.witness2,
                    *sim.project(block.elements()),
                ]
                delta = np.max(abs(rows[index] - direct))
                direct_error = max(direct_error, delta)
                if length <= 3:
                    lp.append((a, length, mq.robustness(block)))
                else:
                    samples.append((N, seed, a, length, path, *rows[index], delta))
            values.append(lp)
        if compare:
            retained.append(np.stack(maps))
        for triplet in zip(*values):
            i, length, _ = triplet[0]
            sim.check(all(x[:2] == (i, length) for x in triplet), "paired endpoints")
            robust.append((N, seed, i, length, *[x[2] for x in triplet]))
        x = maps[0]
        for j, y in enumerate(maps[1:]):
            totals[j, 0] += np.sum((y[:, 0] - x[:, 0])[lengths == 2])
            totals[j, 1] += np.sum(abs(y[:, 2] - x[:, 2])[lengths > 3])
            totals[j, 2] += np.sum(x[lengths > 3, 4] > 1e-8)
    sim.check(
        row_count == 6 * N - 15 and len(robust) == 3 * SAMPLE and len(samples) == 9 * PROBES,
        "missing rows",
    )
    sim.check(direct_error < 1e-9, "direct interval check")
    drift = None
    if compare:
        ref = np.concatenate(retained, axis=1)
        retained.clear()
        drift = 0.0
        first = 0
        for region in regions(N, seed, 61):
            for j, (_, rows) in enumerate(schedule_maps(*region, p)):
                drift = max(drift, np.max(abs(ref[j, first : first + len(rows)] - rows)))
            first += len(rows)
        sim.check(first == row_count and drift < 1e-9, "width dependence")
    stats = []
    for j, method in enumerate(lc.PATHS[1:]):
        labels = [lc.classify(r[4], r[5 + j]) for r in robust]
        observations = totals[j] / np.array([N - 1, 3 * N - 12, 3 * N - 12])
        stats.append(
            (
                N,
                seed,
                method,
                len(robust),
                labels.count("interleaved_only"),
                labels.count("terminal_only"),
                labels.count("unresolved"),
                row_count,
                *observations,
                direct_error,
                drift,
            )
        )
    return stats, robust, samples


def main(out, workers):
    out.mkdir(exist_ok=True, parents=True)
    dense = [verify(seed) for seed in (78000, 78001)]
    sim.write_csv(out / "dense_check.csv", ("seed", "count", "matrix_error"), dense)
    print("Dense check passed", dense, flush=True)
    stats = []
    raw = []
    probes = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        train = list(pool.map(training, TRAIN))
        p, target = lc.calibrate(train)
        sim.write_csv(
            out / "training.csv", ("n", "seed", "constant", "linear", "quadratic", "target"), train
        )
        print("Calibration", p, target, flush=True)
        for batch, short, long in pool.map(assess, [(seed, p) for seed in TEST]):
            stats.extend(batch)
            raw.extend(short)
            probes.extend(long)
            print("Test seed", batch[0][1], flush=True)
    sim.write_csv(
        out / "per_circuit.csv",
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
    sim.write_csv(out / "robustness.csv", ("n", "seed", "start", "length", *lc.PATHS), raw)
    sim.write_csv(
        out / "probes.csv",
        (
            "n",
            "seed",
            "start",
            "length",
            "schedule",
            "purity",
            "fourth",
            "witness2",
            "success",
            "margin",
            "direct_error",
        ),
        probes,
    )
    indices = np.random.default_rng(58113).integers(len(TEST), size=(5000, len(TEST)))
    summary = []
    for model in lc.PATHS[1:]:
        subset = [r for r in stats if r[2] == model]
        rates = np.array([(r[4] + r[5]) / r[3] for r in subset])
        ci = np.percentile(rates[indices].mean(axis=1), [2.5, 97.5])
        summary.append(
            (
                N,
                model,
                p if model == "calibrated" else CUMULATIVE,
                target,
                *[sum(r[k] for r in subset) for k in range(3, 8)],
                *np.mean([r[8:11] for r in subset], axis=0),
                rates.mean(),
                *ci,
            )
        )
        print(summary[-1])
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
        "sha256": {
            Path(path).name: hashlib.sha256(Path(path).read_bytes()).hexdigest()
            for path in (__file__, lc.__file__, sim.__file__)
        },
    }
    (out / "environment.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    main(args.output, args.workers)
