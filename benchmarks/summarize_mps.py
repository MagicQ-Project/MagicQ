"""Verify repeated native MPS timings and compare complex reduced matrices on each CPU.

Run python3 benchmarks/summarize_mps.py after copying the two timings.csv tables from
run_mps.py to applications/data/cpu03-{amd,m4}-mps.csv. Each shape has seven measured repeats.
The four Apple implementation stages are separately archived for reproducible comparisons.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "applications" / "data"
SHAPES = {(n, d, k) for n in (16, 40, 80, 120) for d in (4, 8) for k in (4, 7)}
SHAPE = ["n", "layers", "block"]
STAGES = [
    ("07c64ce", "mps-gauge-svd-m4-03.csv"),
    ("b214641", "mps-gauge-qr-m4-03.csv"),
    ("17973be", "mps-schmidt-bdc-m4-03.csv"),
    ("3f5de27", "cpu03-m4-mps.csv"),
]

def read_cells(path, hashes):
    raw = pd.read_csv(path, float_precision="round_trip")
    required = set(SHAPE + ["backend", "repeat", "input_sha256", "seconds", "purity",
                            "max_matrix_error", "frobenius_error", "machine", "peak_bond"])
    if not required.issubset(raw) or raw.machine.nunique() != 1:
        raise ValueError(f"Invalid MPS timing file: {path}")
    if set(raw.backend) - {"magicq", "aer_mps", "magicq_020"}:
        raise ValueError(f"Unknown backend in {path}")
    for backend in ("magicq", "aer_mps"):
        observed = raw.loc[raw.backend == backend, SHAPE].drop_duplicates()
        if set(observed.itertuples(index=False, name=None)) != SHAPES:
            raise ValueError(f"Incomplete shape grid for {backend} in {path}")
    records = []
    for key, group in raw.groupby(SHAPE + ["backend"], sort=True):
        n, layers, block, backend = key
        if sorted(group.repeat) != list(range(1, 8)) or group.input_sha256.nunique() != 1:
            raise ValueError(f"Bad repeat series in {path}: {key}")
        fixture = group.input_sha256.iloc[0]
        if len(fixture) != 64 or hashes.setdefault((n, layers), fixture) != fixture:
            raise ValueError(f"Nonidentical circuit for {n},{layers} in {path}")
        values = group[["seconds", "purity", "max_matrix_error", "frobenius_error"]].to_numpy()
        if (not np.isfinite(values).all() or (group.seconds <= 0).any()
                or not group.purity.between(2.0**-block - 1e-10, 1.0 + 1e-10).all()
                or (group.frobenius_error > 2e-6).any()):
            raise ValueError(f"Invalid matrix or clock measurement: {path}, {key}")
        qs = 1000 * group.seconds.quantile([.25, .5, .75])
        records.append(dict(machine=group.machine.iloc[0], n=n, layers=layers, block=block,
                            backend=backend, repeats=len(group), q1_ms=qs.iloc[0],
                            median_ms=qs.iloc[1], q3_ms=qs.iloc[2], purity=group.purity.median(),
                            peak_bond=group.peak_bond.max(),
                            max_matrix_error=group.max_matrix_error.max(),
                            frobenius_error=group.frobenius_error.max(), input_sha256=fixture))
    cells = pd.DataFrame(records)
    for shape, group in cells.groupby(SHAPE):
        if group.purity.max() - group.purity.min() > 2e-6:
            raise ValueError(f"Backends disagree on the purity at {shape}, {path}")
    return cells


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--machine", choices=("m4", "amd"), action="append",
                   help="restrict the summary to a single completed platform")
    p.add_argument("--out", type=Path, default=DATA)
    args = p.parse_args()
    machines = args.machine or ["m4", "amd"]
    hashes = {}
    stages = []
    final = []
    for machine in dict.fromkeys(machines):
        if machine == "m4":
            for revision, filename in STAGES:
                all_cells = read_cells(DATA / filename, hashes)
                mq = all_cells[all_cells.backend == "magicq"].copy()
                mq.insert(0, "revision", revision)
                stages.append(mq)
        else:
            all_cells = read_cells(DATA / "cpu03-amd-mps.csv", hashes)
        released = DATA / f"cpu03-{machine}-mps-release.csv"
        if released.exists():
            all_cells = read_cells(released, hashes)
            if machine == "m4":
                mq = all_cells[all_cells.backend == "magicq"].copy()
                mq.insert(0, "revision", "057a7ca")
                stages.append(mq)
        final.append(all_cells)
    summary = pd.concat(final, ignore_index=True).sort_values(["machine", *SHAPE, "backend"])
    args.out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.out / "cpu03-mps-summary.csv", index=False, float_format="%.17g")
    if stages:
        pd.concat(stages, ignore_index=True).to_csv(args.out / "cpu03-mps-stages.csv",
                                                    index=False, float_format="%.17g")
    for machine, part in summary.groupby("machine"):
        pivot = part.pivot(index=SHAPE, columns="backend", values="median_ms")
        ratios = pivot.aer_mps / pivot.magicq
        print(f"{machine}: {len(ratios)} shapes, {sum(ratios>1)} with lower MagicQ median; "
              f"Aer/MagicQ time ratio range {ratios.min():.3g} to {ratios.max():.3g}; "
              f"max entry error {part.max_matrix_error.max():.3g}")


if __name__ == "__main__":
    main()
