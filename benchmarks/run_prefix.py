"""Run the mixed prefix benchmark and retain every timed repetition and accuracy check.

Example: python3 benchmarks/run_prefix.py build/magicq_mixed_prefix_bench prefix.csv --stage final
To repeat the historical stages, compile the same mixed_prefix.cpp driver against those libraries.
"""
import argparse
import csv
import io
from pathlib import Path
import random
import subprocess


SHAPES = [(8, 2), (16, 3), (12, 4), (24, 4), (12, 5)]


def verify_and_save(groups, output):
    rows = []
    for machine, stage, text in groups:
        group = list(csv.DictReader(io.StringIO(text)))
        if len(group) != 7 or sorted(int(row["repeat"]) for row in group) != list(range(1, 8)):
            raise ValueError("Expected seven timed repeats per contraction")
        if any(not (float(r["seconds"]) > 0 and 0 < float(r["full_purity"]) < 1 and
                        float(r["block4_error"]) < 2e-10) for r in group):
            raise ValueError("Failed time, mixedness or numerical cross-check")
        rows.extend(dict(machine=machine, stage=stage, **r) for r in group)
    with output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("executable", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--stage", default="final")
    p.add_argument("--machine", required=True)
    p.add_argument("--order-seed", type=int, default=15931)
    args = p.parse_args()
    shapes = SHAPES.copy()
    random.Random(args.order_seed).shuffle(shapes)
    groups = []
    for n, cap in shapes:
        out = subprocess.check_output([str(args.executable.resolve()), str(n), str(cap), "7"], text=True)
        groups.append((args.machine, args.stage, out))
    verify_and_save(groups, args.output)


if __name__ == "__main__":
    main()
