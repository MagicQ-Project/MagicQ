"""Count complementary one-sided detections on interleaved states only."""

import argparse
import csv
import gzip
from collections import defaultdict
from pathlib import Path

import numpy as np


def coverage(out):
    # Each block is labelled (LP detects, W2 detects, filtered detects, projection detects).
    blocks = defaultdict(dict)
    with gzip.open(out / "intervals.csv.gz", "rt") as f:
        for row in csv.DictReader(f):
            if row["path"] != "interleaved":
                continue
            key = tuple(row[name] for name in ("channel", "p", "seed", "depth"))
            a, length = int(row["start"]), int(row["length"])
            blocks[key][a, a + length] = (
                float(row["robustness"] or 1) > 1 + 1e-6,
                float(row["w2"]) > 1e-8,
                float(row["filtered"] or 0) > 1e-8,
                float(row["margin"]) > 1e-8,
            )
    totals = defaultdict(lambda: np.zeros(10, dtype=int))
    for states in blocks.values():
        for (a, b), (rom, raw, filt, proj) in states.items():
            proper = [x for (i, j), x in states.items() if a <= i and j <= b and (a, b) != (i, j)]
            short_rom = any(x[0] for x in proper)
            other_detection = any(any(x) for x in proper)
            added = proj and not (raw or filt)
            totals[b - a] += np.array(
                [
                    1,
                    rom,
                    raw,
                    filt,
                    proj,
                    raw or filt,
                    raw or filt or proj,
                    added,
                    added and not short_rom,
                    added and not other_detection,
                ]
            )
    with (out / "coverage.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            (
                "length",
                "intervals",
                "rom_positive",
                "w2",
                "filtered",
                "projection",
                "either_moment_witness",
                "any_witness",
                "added_by_projection",
                "added_without_smaller_rom",
                "added_without_any_smaller_detection",
            )
        )
        for length, counts in sorted(totals.items()):
            row = counts.tolist()
            if length > 3:
                row[1] = None
            writer.writerow((length, *row))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    coverage(parser.parse_args().directory)
