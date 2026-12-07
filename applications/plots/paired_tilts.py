"""Geometry-paired tilt differences for Li et al., arXiv:2512.06775v1, Fig. 2.

Run from any directory after collecting the ensembles. The final start time is
a descriptive ordering on the observed integer grid; two pointwise standard
errors do not give a simultaneous confidence region for a crossing time.
"""
from itertools import combinations

import numpy as np
import pandas as pd

from collect03 import DATA, read, save

ENSEMBLES = ["mpemba-raw", "mpemba-convergence", "edge-long03", "edge-short03", "edge-cutoff03"]
GROUP = ["n", "alpha", "cap", "weight_floor", "preparation"]
TILTS = [.2, .3, .4]


def log_ratio(p, q):
    total_p, total_q = p.sum(axis=0), q.sum(axis=0)
    center = np.log(total_p / total_q)
    deleted = np.log((total_p - p) / (total_q - q))
    return center, deleted


def main():
    observations, summaries = [], []
    for name in ENSEMBLES:
        path = DATA / (name + ".csv")
        if not path.exists():
            continue
        raw = read(path)
        if "weight_floor" not in raw:
            raw["weight_floor"] = 1.e-13  # archived v0.2 default
        raw["dephased"] = raw.purity - raw.coherence
        if (raw[["purity", "dephased"]] <= 0).any().any():
            raise ValueError(f"Nonpositive contraction in {name}")
        for key, g in raw.groupby(GROUP):
            wide = g.pivot(index="seed", columns=["theta_pi", "t"], values=["purity", "dephased"])
            times = np.sort(g.t.unique())
            if (len(wide) < 2 or set(g.theta_pi) != set(TILTS) or wide.isna().any().any()
                    or not np.array_equal(times, np.arange(times[-1]+1))):
                raise ValueError(f"Missing or unmatched geometry grid at {key}")
            moments = {}
            for tilt in TILTS:
                p = wide["purity"][tilt].loc[:, times].to_numpy()
                q = wide["dephased"][tilt].loc[:, times].to_numpy()
                moments[tilt] = log_ratio(p, q)
            for low, high in combinations(TILTS, 2):
                low_mean, low_deleted = moments[low]
                high_mean, high_deleted = moments[high]
                difference = low_mean - high_mean
                deleted = low_deleted - high_deleted
                error = np.sqrt((len(wide)-1)*np.mean((deleted-deleted.mean(axis=0))**2,axis=0))
                fields = dict(zip(GROUP,key),source_table=name,geometry_count=len(wide),
                              theta_low_pi=low,theta_high_pi=high)
                for t, value, se in zip(times, difference, error):
                    observations.append(dict(fields,t=t,difference_nats=value,paired_se_nats=se))
                # Find the suffix above two pointwise SEs, only for >=8 geometries.
                above = difference > 2*error + 1.e-12
                suffix = np.logical_and.accumulate(above[::-1])[::-1]
                visits = times[(times>0) & suffix]
                start = visits[0] if len(visits) and len(wide)>=8 else np.nan
                summaries.append(dict(fields,common_last_t=times[-1],first_sustained_t=start,
                                      final_difference_nats=difference[-1],final_paired_se_nats=error[-1]))
    save(pd.DataFrame(observations),"paired-tilts03")
    save(pd.DataFrame(summaries),"paired-tilt-order03")


if __name__ == "__main__":
    main()

