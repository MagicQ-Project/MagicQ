"""Merge complete nine-observable time slices from original Slurm allocations and retries.

Example: python3 applications/plots/collect_edge03.py cut results/2057954 results/2058169
For each predeclared (size, alpha, cap) include only the time window reached by every seed.
All additional complete slices are retained in the observed table and marked in the coverage table.
"""
import argparse
from io import BytesIO
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from collect03 import EDGE, save

PREPS = {"TFS", "TNS", "TDWS"}
TILTS = {.2, .3, .4}
VALUES = ["purity", "coherence", "max_discarded", "weight_floor", "peak_bond"]
KEY = ["t", "preparation", "theta_pi"]


def settings(kind):
    if kind == "edge":
        return [(52,5.,24,256,k) for k in range(731,781)]
    groups = [(1.5,12,96,8), (1.5,12,128,8), (5.,20,1200,8), (1.5,4,1200,2)]
    return [(48,alpha,time,cap,k) for alpha,time,cap,count in groups
            for k in range(731,731+count)]


def whole_slices(path, key):
    # A timed-out Slurm writer can end halfway through a *numeric* field.
    # Its prefix can parse as a plausible integer (e.g. "2" of "256").
    # The simulator always terminates every fully emitted record with LF.
    data = path.read_bytes()
    complete_bytes = data[:data.rfind(b"\n")+1]
    if not complete_bytes:
        return pd.DataFrame()
    rows = pd.read_csv(BytesIO(complete_bytes), dtype=str)
    if not all(col in rows for col in EDGE+VALUES):
        raise ValueError(f"Invalid schema in {path}")
    for column in EDGE+VALUES:
        if column != "preparation":
            rows[column] = pd.to_numeric(rows[column],errors="coerce")
    n,alpha,target,cap,seed = key
    complete = []
    for t in range(target+1):
        block = rows[rows.t == t]
        if len(block) != 9 or block[EDGE+VALUES].isna().any().any():
            if not rows[rows.t > t].empty:
                raise ValueError(f"Interior truncation or malformed data at t={t}: {path}")
            break
        if (set(zip(block.preparation,block.theta_pi)) != set(product(PREPS,TILTS)) or
            not np.isfinite(block[VALUES]).all().all() or
            not ((block.n==n)&(block.alpha==alpha)&(block.cap==cap)&(block.seed==seed)).all() or
            not (block.purity > 0).all() or not ((block.purity - block.coherence) > 0).all()):
            raise ValueError(f"Corrupt trajectory at t={t}: {path}")
        complete.append(block)
    return pd.concat(complete,ignore_index=True) if complete else pd.DataFrame()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind",choices=("edge","cut"))
    p.add_argument("folders",type=Path,nargs="+")
    args = p.parse_args()
    keys = settings(args.kind)
    best = {}
    source = {}
    for folder in args.folders:
        for path in sorted(folder.glob("edge-*.csv")):
            _,n,alpha,target,cap,seed = path.stem.split("-")
            key = int(n),float(alpha),int(target),int(cap),int(seed)
            if key not in keys:
                continue
            block = whole_slices(path,key)
            old = best.get(key,pd.DataFrame())
            if len(old) and len(block):
                merged = old.merge(block,on=KEY,validate="one_to_one",suffixes=("_a","_b"))
                if len(merged) != min(len(old),len(block)):
                    raise ValueError(f"Incompatible trajectories for {key}")
                for v in VALUES:
                    if not np.allclose(merged[v+"_a"],merged[v+"_b"],rtol=2e-8,atol=1e-11):
                        raise ValueError(f"Rerun disagreement for {key}: {v}")
            if key not in best or len(block)>len(old):
                best[key] = block
                source[key] = folder.name
    if set(best)!=set(keys):
        raise ValueError(f"Missing planned input files: {sorted(set(keys)-set(best))}")
    ends = {k:len(best[k])//9-1 for k in keys}
    horizons = {k[:-1]:min(ends[j] for j in keys if j[:-1]==k[:-1]) for k in keys}
    if args.kind=="edge" and any(ends[k]!=k[2] for k in keys):
        raise ValueError("The 50-seed size extension is still incomplete")
    stem = "edge-short" if args.kind=="edge" else "edge-cutoff"
    coverage = []
    usable = []
    observed = []
    for key in keys:
        n,alpha,target,cap,seed = key
        horizon = horizons[key[:-1]]
        coverage.append(dict(n=n,alpha=alpha,cap=cap,seed=seed,planned_max_t=target,
                             complete_through_t=ends[key],common_through_t=horizon,source_run=source[key]))
        if ends[key] >= 0:
            observed.append(best[key])
            if horizon >= 0:
                usable.append(best[key][best[key].t<=horizon])
    if not usable:
        raise ValueError("There are no complete common time slices")
    save(pd.concat(usable,ignore_index=True).sort_values(EDGE),stem+"03")
    save(pd.DataFrame(coverage),stem+"-coverage03")
    if args.kind == "cut":
        save(pd.concat(observed,ignore_index=True).sort_values(EDGE),stem+"-observed03")
    for k,t in horizons.items():
        print(f"N={k[0]}, alpha={k[1]}, cap={k[3]}, common last time={t} of {k[2]}")


if __name__=="__main__":
    main()
