"""A separate dephasing fit for each local marginal of the ten-site study.

Only for sensitivity analysis. The resulting marginals need not agree on
their overlaps, so they do not define one physical chain.
"""

import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np

import magicq as mq
import simulate


def solve(block, target):
    """Return None if no physical terminal dephasing reaches the target."""
    n = block.qubits()
    r = mq.PauliDensity.from_density(block).coefficients()
    powers = [sum(((i >> (2 * j)) & 3) in (1, 2) for j in range(n)) for i in range(len(r))]
    a = np.bincount(powers, weights=r * r / (2**n), minlength=n + 1)
    if target < a[0] - 1e-10 or target > sum(a) + 1e-10:
        return None
    if sum(a[1:]) < 1e-14:
        return 0.0
    lo, hi = 0.0, 1.0
    for _ in range(55):
        x = (lo + hi) / 2
        if np.polynomial.polynomial.polyval(x, a) < target:
            lo = x
        else:
            hi = x
    return 1.0 - np.sqrt((lo + hi) / 2)


def main(directory):
    meta = json.loads((directory / "environment.json").read_text())
    if (meta["n"], meta["depths"], meta["rates"], meta["channels"]) != (
        10,
        [4],
        [0.09],
        ["dephase"],
    ):
        raise ValueError("Expected the ten-site dephasing study")
    with gzip.open(directory / "intervals.csv.gz", "rt") as stream:
        states = {
            (int(r["seed"]), int(r["start"]), int(r["length"])): r
            for r in csv.DictReader(stream)
            if r["path"] == "interleaved" and int(r["length"]) <= 3
        }
    simulate.N, simulate.DEPTHS = 10, (4,)
    rows, per_seed = [], []
    first, count = meta["held_out"]
    for seed in range(first, first + count):
        state = mq.State.plus(10)
        for layer in simulate.layers(seed):
            layer.apply(state)
        clean = mq.Density.pure(state)
        matched = forward = backward = ambiguous = 0
        for i in range(10):
            for length in range(1, min(3, 10 - i) + 1):
                block = clean.reduced(list(range(i, i + length)))
                ref = states.pop((seed, i, length))
                target, actual = float(ref["purity"]), float(ref["robustness"])
                p = solve(block, target)
                prefix = (seed, i, length, target, actual)
                if p is None:
                    rows.append((*prefix, None, None, None))
                    continue
                simulate.noisy(block, "dephase", p)
                error = block.purity() - target
                if abs(error) > 1e-10:
                    raise RuntimeError("purity calibration failed")
                est = mq.robustness(block)
                matched += 1
                forward += int(actual > 1 + 1e-6 and est <= 1 + 1e-10)
                backward += int(est > 1 + 1e-6 and actual <= 1 + 1e-10)
                ambiguous += int(any(1 + 1e-10 < x <= 1 + 1e-6 for x in (est, actual)))
                rows.append((*prefix, p, error, est))
        per_seed.append((matched, forward, backward, ambiguous))
    if states:
        raise RuntimeError("unexpected intervals")
    simulate.write_csv(
        directory / "local_match.csv",
        (
            "seed",
            "start",
            "length",
            "target",
            "interleaved_rom",
            "terminal_p",
            "residual",
            "terminal_rom",
        ),
        rows,
    )
    counts = np.array(per_seed)
    index = np.random.Generator(np.random.PCG64(58113)).integers(count, size=(5000, count))
    samples = counts[index].sum(1)
    intervals = np.percentile((samples[:, 1] + samples[:, 2]) / samples[:, 0], [2.5, 97.5])
    total = counts.sum(0).tolist()
    result = dict(
        intervals=len(rows),
        matched=total[0],
        interleaved_only=total[1],
        terminal_only=total[2],
        unresolved=total[3],
        rate=(total[1] + total[2]) / total[0],
        ci=intervals.tolist(),
        max_purity_residual=max(abs(row[6]) for row in rows if row[6] is not None),
    )
    print(result)
    (directory / "local_summary.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    main(parser.parse_args().directory)
