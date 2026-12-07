"""Summarize seven measured repeats of every full mixed-MPO prefix scan.

Tables are output by run_prefix.py. Their complete-chain purities and witnesses
must agree across implementations for each (machine, size, bond). Differences
between wall clocks from different machines are never used in a speed ratio.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from run_prefix import SHAPES

DATA = Path(__file__).resolve().parents[1] / "applications" / "data"


def main():
    stats = []
    for machine, filename in (("Apple_M4","cpu03-m4-prefix.csv"),
                              ("AMD_EPYC_7H12","cpu03-amd-prefix.csv")):
        path = DATA / filename
        if not path.exists():
            continue
        raw = pd.read_csv(path, float_precision="round_trip")
        fields = ["stage","n","pure_cap","repeat"]
        if (set(raw.machine) != {machine} or raw.duplicated(fields).any()
                or (raw.seconds <= 0).any() or not np.isfinite(raw.seconds).all()
                or raw.block4_error.max() >= 2.e-10):
            raise ValueError(f"Invalid or unmatched input in {filename}")
        stages = set(raw.stage)
        if not {"ordered_loops","fused_gemm"} <= stages:
            raise ValueError(f"Missing historical control in {filename}")
        if set(zip(raw.n,raw.pure_cap)) != set(SHAPES):
            raise ValueError(f"Incomplete sweep in {filename}")
        for (n,cap), cell in raw.groupby(["n","pure_cap"]):
            if (set(cell.stage) != stages or cell.peak_mpo_bond.nunique() != 1
                    or cell.full_purity.max() - cell.full_purity.min() > 2.e-10
                    or np.ptp(cell.full_w2_bits) > 2.e-10):
                raise ValueError(f"Different states at {machine}, {n}, {cap}")
            base_ms = 1000 * cell.loc[cell.stage=="ordered_loops","seconds"].median()
            for stage, group in cell.groupby("stage"):
                if sorted(group.repeat) != list(range(1,8)):
                    raise ValueError("Expected seven timed repeats")
                ms = 1000 * group.seconds
                stats.append(dict(machine=machine,stage=stage,n=n,pure_cap=cap,
                                  peak_mpo_bond=cell.peak_mpo_bond.iloc[0],repeats=len(ms),
                                  median_ms=ms.median(),q25_ms=ms.quantile(.25),q75_ms=ms.quantile(.75),
                                  speedup_vs_ordered=base_ms/ms.median(),max_block4_error=group.block4_error.max(),
                                  cross_stage_w2_spread=np.ptp(cell.full_w2_bits)))
    if not stats:
        raise ValueError("No archived prefix timings")
    out = pd.DataFrame(stats)
    out.to_csv(DATA/"cpu03-prefix-summary.csv", index=False, float_format="%.17g")
    print(out[["machine","stage","n","peak_mpo_bond","median_ms","speedup_vs_ordered"]].to_string(index=False))


if __name__ == "__main__":
    main()

