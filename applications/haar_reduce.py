"""Aggregate complete, independent MagicQ ED trajectories, with natural logs.

Usage: python3 haar_reduce.py n08.csv n10.csv >ed.csv
"""

import argparse
import csv
import gzip
import math
from pathlib import Path
import sys

import numpy as np


def load(inputs):
    trajectories = {}
    samples = set()
    seed = None
    for path in inputs:
        with (gzip.open if path.suffix == ".gz" else open)(path, "rt", newline="") as stream:
            reader = csv.reader(stream)
            header = next(reader)
            if header != ["n", "seed", "sample"] + [f"z{t}" for t in range(1, 21)]:
                raise ValueError(f"Expected 20 depth columns in {path}")
            for row in reader:
                n, s, sample = map(int, row[:3])
                if not 2 <= n <= 24 or n % 2 or sample < 0 or len(row) != 23:
                    raise ValueError(f"Invalid trajectory in {path}")
                if seed is None:
                    seed = s
                if s != seed or (n, sample) in samples:
                    raise ValueError("Different seeds or overlapping sample ranges")
                samples.add((n, sample))
                trajectories.setdefault(n, {})[sample] = list(map(float, row[3:]))
    return trajectories


def summarize(n, values):
    if len(values) < 2:
        raise ValueError("At least two independent trajectories required")
    z = np.array([values[s] for s in sorted(values)])
    if not np.all((2.0 ** (-n) - 1e-11 <= z) & (z <= 1 + 1e-11)):
        raise ValueError("Invalid fourth moments")
    count = len(z)
    entropy = -np.log(z)
    q = entropy.mean(axis=0)
    q_se = entropy.std(axis=0, ddof=1) / np.sqrt(count)
    mean = z.mean(axis=0)
    z_se = z.std(axis=0, ddof=1) / np.sqrt(count)
    ann = -np.log(mean)
    ann_se = z_se / mean
    haar = math.log((2**n + 3) / 4)
    if np.any(q + 1e-12 < ann):
        raise ValueError("Jensen inequality failed")
    # The first layer factorizes into n/2 independent Haar states on two qubits.
    theory = (n / 2) * math.log(7 / 4)
    if count >= 500 and abs(theory - ann[0]) > 6 * ann_se[0]:
        raise ValueError("First-layer analytic check failed")
    print(
        f"N={n} samples={count} first-layer annealed={ann[0]:.7f} "
        f"+/- {ann_se[0]:.7f} exact={theory:.7f} late ED={q[-1]:.7f} "
        f"+/- {q_se[-1]:.7f} Haar={haar:.7f}",
        file=sys.stderr,
    )
    for i in range(z.shape[1]):
        yield [
            n,
            i + 1,
            count,
            q[i],
            q_se[i],
            ann[i],
            ann_se[i],
            haar,
            haar - q[i],
            haar - ann[i],
            mean[i],
            z_se[i],
        ]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", nargs="+", type=Path)
    sets = load(p.parse_args().inputs)
    if not sets:
        raise ValueError("No trajectories")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    rows = [row for n in sorted(sets) for row in summarize(n, sets[n])]
    writer.writerow(
        "n,t,samples,m2,sem,annealed,annealed_sem,haar,delta,annealed_delta,zeta,zeta_sem".split(
            ","
        )
    )
    writer.writerows(rows)


if __name__ == "__main__":
    main()
