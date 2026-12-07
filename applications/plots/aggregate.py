"""Summarize the ensembles distributed with the software paper.

Optional --collect and --open arguments import original per-job CSV outputs.
Without arguments this script uses the archived per-realization tables.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"
XIAO_SEEDS = set(range(4100, 4180))


def collect(root, pattern, destination):
    files = sorted(root.glob(pattern))
    if not files:
        raise ValueError(f"No files match {root / pattern}")
    rows = pd.concat([pd.read_csv(path) for path in files], ignore_index=True)
    rows.to_csv(DATA / destination, index=False, float_format="%.15g")


def li_curve(group):
    # Both replica contractions use the same random gate-pair geometry.
    p = group["purity"].to_numpy()
    q = p - group["coherence"].to_numpy()
    n = len(p)
    mean = np.log(p.mean() / q.mean())
    leave_one_out = np.log((p.sum() - p) / (q.sum() - q))
    error = np.sqrt((n - 1) * np.mean((leave_one_out - leave_one_out.mean()) ** 2))
    return dict(n_geometry=n, delta=mean, se=error, largest_loss=group.max_discarded.max())


def summarize_li():
    frames = []
    keys = ["cap", "alpha", "preparation", "theta_pi", "t"]
    for filename, required in [("mpemba-raw.csv", 50), ("mpemba-convergence.csv", 4)]:
        table = pd.read_csv(DATA / filename)
        for name, group in table.groupby(keys):
            if group.seed.nunique() != required or len(group) != required:
                raise ValueError("Incomplete or duplicate geometry ensemble")
            frames.append({**dict(zip(keys, name)), **li_curve(group)})
    pd.DataFrame(frames).to_csv(DATA / "mpemba-summary.csv", index=False)


def read_circuits(file, times, sublayers_per_tick=1):
    series = pd.read_csv(DATA / file)
    if set(series.seed) != XIAO_SEEDS:
        raise ValueError(f"Unexpected set of circuit seeds in {file}")
    for _, trajectory in series.groupby("seed"):
        if set(trajectory.t) != set(times) or len(trajectory) != len(times):
            raise ValueError(f"Missing or duplicate time in {file}")
    return series.assign(sublayers=series.t * sublayers_per_tick)


def summarize_gaps(series, output):
    # Estimate the plateau within each seed before computing errors across seeds.
    plateaus = series[series.sublayers.isin([64, 80, 96])].groupby("seed").m2_bits.mean()
    series = series.assign(plateau=series.seed.map(plateaus))
    results = []
    for layer, group in series.groupby("sublayers"):
        gap_by_seed = group.plateau - group.m2_bits
        gap = gap_by_seed.mean()
        se = gap_by_seed.sem()
        resolved = gap > 2 * se
        results.append(dict(
            sublayers=layer, periods=layer / 2, m2=group.m2_bits.mean(),
            m2_se=group.m2_bits.sem(), plateau=group.plateau.mean(),
            gap=gap, gap_se=se, inverse=1 / gap if resolved else np.nan,
            inverse_low=1 / (gap + se) if resolved else np.nan,
            inverse_high=1 / (gap - se) if resolved else np.nan,
        ))
    pd.DataFrame(results).to_csv(DATA / output, index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", nargs=4, type=Path, metavar=("LI", "LIU", "XIAO", "ODD"))
    parser.add_argument("--open", type=Path, help="directory of open-boundary control trajectories")
    args = parser.parse_args()
    if args.collect:
        li, liu, xiao, odd = args.collect
        collect(li, "li-*.csv", "mpemba-raw.csv")
        collect(li, "check-*.csv", "mpemba-convergence.csv")
        collect(liu, "ising-*.csv", "ising.csv")
        collect(xiao, "xiao16-*.csv", "diffusion-raw.csv")
        collect(odd, "odd-*.csv", "diffusion-odd.csv")
    if args.open:
        collect(args.open, "open-*.csv", "boundary-raw.csv")
    summarize_li()
    periods = read_circuits("diffusion-raw.csv", [*range(13), 32, 40, 48], 2)
    odd = read_circuits("diffusion-odd.csv", [1, 3, 5, 7, 9])
    summarize_gaps(pd.concat([periods, odd]), "diffusion-summary.csv")
    open_chain = read_circuits("boundary-raw.csv", [*range(10), 64, 80, 96])
    summarize_gaps(open_chain, "boundary-summary.csv")


if __name__ == "__main__":
    main()
