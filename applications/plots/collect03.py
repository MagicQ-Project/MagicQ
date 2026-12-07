"""Collect completed v0.3 trajectories or recompute statistics from archived raw CSVs.

python3 applications/plots/collect03.py tn /path/to/results/JOBID
python3 applications/plots/collect03.py summarize
The optional last command works after the corresponding raw tables are present.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from aggregate import li_curve

DATA = Path(__file__).resolve().parents[1] / "data"
TN = ["n", "parameter", "seed"]
EDGE = ["n", "alpha", "cap", "seed", "t", "preparation", "theta_pi"]
TIME = ["n", "seed", "t"]
# Each invocation corresponds to one trajectory or one independent sweep parameter.
STUDIES = {
    "tn": [("tn-ground-*.csv", "tn-ising03", 44, TN),
           ("tn-phase-*.csv", "tn-phase03", 51, TN)],
    "rings": [("tn-ground-*.csv", "tn-ising03", 44, TN)],
    "determinant": [("determinant-*.csv", "tn-ising-determinant03", 44, ["n","h"])],
    "gauss": [("gaussian-*.csv", "ising-size03", 54, ["n", "h"])],
    "edge": [("edge-*.csv", "edge-short03", 50, EDGE)],
    "slow": [("edge-*.csv", "edge-long03", 12, EDGE)],
    "cut": [("edge-*.csv", "edge-cutoff03", 26, EDGE)],
    "shallow": [("shallow-*.csv", "xiao-shallow03", 320, ["n", "seed", "sublayer"])],
    "deep": [("deep-*.csv", "xiao-deep03", 32, TIME)],
    "wide": [("wide-*.csv", "xiao-wide03", 8, TIME)],
    "replica": [("replica-*.csv", "replica-ising03", 17, ["n", "h", "cap"])],
    "mixed": [("mixed-*.csv", "mixed-prefix03", 31, ["n","h","cap","method","ell"])],
    "critical": [("critical-*.csv", "mixed-critical03", 16, ["n","h","cap","ell"])],
    "mixed-fields": [("field-*.csv", "mixed-fields03", 3, ["n","h","cap","ell"])],
    "mixed-sampling": [("draw-*.csv", "mixed-sampling03", 72, ["n","h","cap","ell","seed"])],
    "noisy-open": [("noisy-*.csv", "mixed-noisy-open03", 60, ["n","p","seed","depth"])],
    "noisy-ring": [("noisy-*.csv", "mixed-noisy-ring03", 60, ["n","p","seed","depth"])],
}
DEEP_TIMES = [0,1,2,4,6,8,12,16,24,32,48,64,80,96,128,160,192]
WIDE_TIMES = [0,4,8,16,32,64,96,128,160,192]

def save(table, filename):
    # Seventeen significant digits preserve double round-trips. Broadcast only complete tables.
    final = DATA / (filename + ".csv")
    temp = final.with_suffix(".part")
    table.to_csv(temp, index=False, float_format="%.17g", na_rep="nan")
    temp.replace(final)
    print(f"{final.name}: {len(table)} rows")

def read(path):
    return pd.read_csv(path, float_precision="round_trip")

def collect(key, folder):
    for pattern, name, count, keys in STUDIES[key]:
        files = sorted(folder.glob(pattern))
        if len(files) != count:
            raise ValueError(f"{pattern}: expected {count} complete files, found {len(files)}")
        separate = []
        for path in files:
            d = read(path)
            if key in {"tn", "gauss", "rings", "determinant", "mixed-sampling"}: expected = 1
            elif key in {"edge", "slow", "cut"}:
                last = int(path.stem.split("-")[3])
                expected = 9 * (last + 1)
                if set(d.t) != set(range(last + 1)):
                    raise ValueError(f"Truncated trajectory: {path}")
            elif key == "shallow": expected = 3
            elif key == "replica": expected = 5
            elif key == "mixed":
                expected=int(path.stem.split("-")[-2])
                if sorted(d.ell)!=list(range(1,expected+1)): raise ValueError(f"Incomplete prefix scan: {path}")
            elif key in {"critical","mixed-fields"}:
                expected = 80 if key=="mixed-fields" else int(path.stem.split("-")[1])
                if sorted(d.ell) != list(range(1,expected+1)): raise ValueError(f"Incomplete critical scan: {path}")
            elif key.startswith("noisy-"):
                timeline = list(range(13)) + list(range(14,121,2))
                expected = len(timeline)
                if sorted(d.depth)!=timeline: raise ValueError(f"Incomplete circuit trajectory: {path}")
                d["boundary"] = key.removeprefix("noisy-")
            else:
                timeline = DEEP_TIMES if key == "deep" else WIDE_TIMES
                expected = len(timeline)
                if sorted(d.t) != timeline: raise ValueError(f"Unexpected trajectory clock: {path}")
            if len(d) != expected: raise ValueError(f"{path} has {len(d)} of {expected} rows")
            separate.append(d)
        table = pd.concat(separate, ignore_index=True)
        if table.duplicated(keys).any(): raise ValueError(f"Duplicate observations in {pattern}")
        save(table.sort_values(keys), name)

def summarize_mixed_sampling():
    path = DATA / "mixed-sampling03.csv"
    if not path.exists():
        return
    records = []
    columns = ["n", "h", "cap", "cutoff", "ell"]
    ln2 = np.log(2.)
    for key, group in read(path).groupby(columns):
        if set(group.seed) != set(range(15931,15939)) or (group.shots != 4096).any():
            raise ValueError(f"Incomplete independent Pauli batches at {key}")
        if np.ptp(group.log2_purity.to_numpy()) > 1e-9:
            raise ValueError(f"Different MPO purities in a single ensemble at {key}")
        # Pool the *unlogged* sample means of Y=|tr(rho P)|². The recorded
        # delta error in nats is precisely SE(mean Y) / mean Y from the driver.
        shots = group.shots.to_numpy()
        means = np.exp2(group.log2_mean_pauli_sq.to_numpy())
        count = int(shots.sum())
        mean = np.average(means, weights=shots)
        sample_variances = shots * (group.w2_delta_se_nats.to_numpy() * means)**2
        sums = np.sum((shots-1)*sample_variances + shots*(means-mean)**2)
        error = np.sqrt(sums / (count*(count-1)))
        log_p = ln2 * group.log2_purity.mean()
        log_z = log_p + ln2 * key[-1]
        def witness(x):
            return 2*log_p - np.clip(np.log(x) if x > 0 else -np.inf, -log_z, 0)
        radius = np.sqrt(np.log(40.)/(2*count))
        records.append(dict(zip(columns,key), shots=count, independent_batches=len(group),
                            log_purity_nats=log_p, w2_nats=witness(mean),
                            w2_delta_se_nats=error/mean, w2_lower95_nats=witness(mean+radius),
                            w2_upper95_nats=witness(mean-radius), direct_w2_nats=group.direct_w2_nats.mean()))
    save(pd.DataFrame(records),"mixed-sampling-summary03")

def summarize():
    summarize_mixed_sampling()
    noisy = [DATA / f"mixed-noisy-{bc}03.csv" for bc in ("open","ring")]
    if all(path.exists() for path in noisy):
        raw = pd.concat([read(path) for path in noisy], ignore_index=True)
        result = raw.groupby(["boundary","n","p","depth"]).agg(
            seeds=("seed","nunique"),w3_nats=("w3_nats","mean"),w3_se=("w3_nats","sem"),
            filtered_w3_nats=("filtered_w3_nats","mean"),filtered_w3_se=("filtered_w3_nats","sem")
        ).reset_index()
        if (result.seeds != 10).any(): raise ValueError("Expected ten circuit samples per depth")
        save(result,"mixed-noisy-summary03")
    edge = [DATA / (s + ".csv") for s in ("edge-short03", "edge-long03", "edge-cutoff03")]
    if any(p.exists() for p in edge):
        records = []
        for path in edge:
            if not path.exists():
                continue
            raw = read(path)
            groups = ["n", "alpha", "cap", "weight_floor", "preparation", "theta_pi", "t"]
            for name, g in raw.groupby(groups):
                if len(g) < 2 or len(g) != g.seed.nunique():
                    raise ValueError(f"Insufficient or duplicated seeds at {name} in {path}")
                records.append({**dict(zip(groups, name)), **li_curve(g),
                                "peak_bond": g.peak_bond.max()})
        save(pd.DataFrame(records), "mpemba-summary03")
    for study in ("deep", "wide"):
        path = DATA / f"xiao-{study}03.csv"
        if not path.exists(): continue
        records = []
        for n, g in read(path).groupby("n"):
            if not (g.fourth > 0).all(): raise ValueError("Nonpositive moment")
            recent = g[g.t.isin([128,160,192])].groupby("seed").m2_bits.mean()
            early_points = [64,80,96] if study == "deep" else [64,96]
            earlier = g[g.t.isin(early_points)].groupby("seed").m2_bits.mean()
            shift = recent - earlier
            for t, samples in g.groupby("t"):
                x = samples.set_index("seed")
                gap = recent - x.m2_bits
                records.append(dict(n=n, draws=x.draws.iloc[0], t=t, periods=t/2,
                                    seeds=len(x), mean_m2_bits=x.m2_bits.mean(),
                                    se_m2_bits=x.m2_bits.sem(), plateau_bits=recent.mean(),
                                    gap_bits=gap.mean(), gap_se=gap.sem(),
                                    plateau_shift_bits=shift.mean(), plateau_shift_se=shift.sem(),
                                    largest_relative_block_se=(x.block_se/x.fourth).max()))
        save(pd.DataFrame(records), "xiao-"+study+"-summary03")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("study", choices=[*STUDIES,"summarize"])
    ap.add_argument("folder", nargs="?", type=Path)
    args = ap.parse_args()
    if args.study == "summarize": summarize()
    elif args.folder is None: ap.error("supply the directory of completed per-run CSV files")
    else: collect(args.study, args.folder)
