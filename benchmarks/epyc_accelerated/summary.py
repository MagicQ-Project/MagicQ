"""Summarize elapsed times and independently checked analytic errors."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import median

groups = defaultdict(list)
for path in sorted((Path(__file__).parent / "results").glob("*.csv")):
    with path.open() as stream:
        for r in csv.DictReader(stream):
            groups[(r["kind"], int(r["n"]), int(r["workers"]))].append(r)

print("kind,n,workers,repeats,median_moments_s,median_scan101_s,max_err2,max_err4,max_err_w2")
for key, rows in sorted(groups.items()):
    times = [median(float(r[k]) for r in rows) for k in ("moments_s", "scan101_s")]
    errors = [max(float(r[k]) for r in rows) for k in ("max_err2", "max_err4", "max_err_w2")]
    if any(not (x < 1e-7) for x in errors):
        raise ValueError(f"Analytic check failed at {key}")
    print(*key, len(rows), *times, *errors, sep=",")
