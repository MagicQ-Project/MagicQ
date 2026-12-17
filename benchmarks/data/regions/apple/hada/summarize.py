"""Reduce paired M4 runs to one ratio per state and then one median per size."""

from __future__ import annotations

import csv
import sys
from pathlib import Path
from statistics import median


def summarize(path, sizes, repeats):
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    seeds = list(range(9510, 9515))
    expected = [(n, s, r) for n in sizes for s in seeds for r in range(1, repeats + 1)]
    if [(int(x["n"]), int(x["seed"]), int(x["repeat"])) for x in rows] != expected:
        raise ValueError("unexpected size, seed, or repeat")
    for n in sizes:
        group = [row for row in rows if int(row["n"]) == n]
        times = []
        for s in seeds:
            samples = [r for r in group if int(r["seed"]) == s]
            if len({r["input_sha256"] for r in samples}) != 1:
                raise ValueError("inputs changed across repetitions")
            times.append(
                tuple(median(float(r[k]) for r in samples) for k in ("magicq_s", "hadamag_s"))
            )
        speed = [h / m for m, h in times]
        yield dict(
            n=n,
            seeds=len(seeds),
            repeats=repeats,
            magicq_ms=1e3 * median(m for m, _ in times),
            hadamag_ms=1e3 * median(h for _, h in times),
            median_paired_ratio=median(speed),
            min_ratio=min(speed),
            max_ratio=max(speed),
            max_abs_error_bits=max(float(r["abs_error_bits"]) for r in group),
            max_lost_norm=max(float(r["hadamag_lost_norm"]) for r in group),
        )


if __name__ == "__main__":
    base = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent
    results = list(summarize(base / "timings.csv", (8, 10, 12, 14), 3))
    results.extend(summarize(base / "timings16.csv", (16,), 1))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(results[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(results)
