"""Recalculate every curve discrepancy and the charge-mode exponent in the paper."""
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"


def read(name):
    return pd.read_csv(DATA / (name + ".csv"))


def residuals(name, table, reference, keys, computed, published):
    pairs = reference.merge(table, on=keys, how="left", validate="one_to_one")
    if pairs[computed].isna().any():
        raise ValueError(f"Missing or unresolved data in {name}")
    difference = pairs[computed] - pairs[published]
    print(f"{name}: {len(pairs)} points, RMSE {np.sqrt(np.mean(difference**2)):.8g}, "
          f"max absolute difference {np.abs(difference).max():.8g}")


def main():
    keys = ["alpha", "preparation", "theta_pi", "t"]
    li = read("mpemba-summary").query("cap == 48")
    residuals("Li Fig. 2, nats", li, read("reference-li"), keys, "delta", "reference_nats")
    fine = read("mpemba-summary").query("cap == 72")
    raw = read("mpemba-raw").query("731 <= seed <= 734")
    paired = raw.groupby(keys, as_index=False)[["purity", "coherence"]].mean()
    paired["matched"] = np.log(paired.purity / (paired.purity - paired.coherence))
    residuals("Li, cap 48 to 72 on identical seeds", fine, paired, keys, "delta", "matched")
    residuals("Liu Fig. 5(a), nats/site", read("ising"), read("reference-liu"),
              ["h"], "density_nats", "reference_nats")
    residuals("Xiao Fig. 1(e), bits/site", read("onset"), read("reference-onset"),
              ["sublayers"], "annealed_bits_per_site", "reference_bits")
    reference = read("reference-xiao")
    for filename, boundary, clock in [("diffusion-summary","periodic","sublayers"),
                                      ("diffusion-summary","periodic","periods"),
                                      ("boundary-summary","open","sublayers")]:
        series = read(filename).rename(columns={clock: "t"})
        series = series[series.t.isin(reference.t)].copy()
        series["t"] = series.t.astype(int)
        residuals(f"Xiao Fig. 2(a), {boundary} {clock}, inverse bits", series,
                  reference, ["t"], "inverse", "reference_inverse_gap")
    kernel = read("charge-kernel").query("64 <= periods <= 1024")
    slope, _ = np.polyfit(np.log(kernel.periods), np.log(kernel.fourth), 1)
    print(f"Gate-averaged charge fourth moment, log-log slope = {slope:.8f}")


if __name__ == "__main__":
    main()
