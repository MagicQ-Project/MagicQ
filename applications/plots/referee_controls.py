"""Run the C++ circuit-convention scans requested in the internal CPC review."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import io
import itertools
from pathlib import Path
import subprocess


def run(command):
    completed = subprocess.run(command, check=True, text=True, capture_output=True)
    rows = list(csv.DictReader(io.StringIO(completed.stdout)))
    if not rows:
        raise ValueError(f"no rows from {command}")
    return rows


def save(path, groups):
    with path.open("w", newline="") as stream:
        writer = None
        for rows in groups:
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
                writer.writeheader()
            writer.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("build", type=Path)
    ap.add_argument("destination", type=Path)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--pilot", action="store_true")
    args = ap.parse_args()
    if args.workers < 1:
        ap.error("use at least one worker")
    build = args.build.resolve()
    out = args.destination
    out.mkdir(parents=True, exist_ok=True)
    sizes = [4] if args.pilot else [8, 10]
    seeds = [14701] if args.pilot else range(14701, 14717)
    depth = "8" if args.pilot else "24"
    layouts = itertools.product(
        sizes, seeds, ["open", "ring"], ["zero", "plus"], ["even", "odd"], ["local-first", "cnot-first"]
    )
    noisy = (
        [build / "magicq_noisy_witness", str(n), depth, ".002", str(seed), bc, state, first, order]
        for n, seed, bc, state, first, order in layouts
    )
    # The phase angles, seeds and sizes are fixed before inspecting any results.
    phases = itertools.product(
        [12] if args.pilot else [16, 32, 48],
        [0.25] if args.pilot else [0.125, 0.25],
        [45001] if args.pilot else [45001, 45002, 45003],
    )
    phase = (
        [
            build / "magicq_mps_magic",
            "brickwork",
            str(n),
            str(phi),
            "64" if args.pilot else "4096",
            "128",
            "1e-14",
            str(seed),
            str(n),
        ]
        for n, phi, seed in phases
    )
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        save(out / "noisy-layouts.csv", pool.map(run, noisy))
        save(out / "brickwork.csv", pool.map(run, phase))


if __name__ == "__main__":
    main()
