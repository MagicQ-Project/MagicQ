"""Paired delete-one-geometry errors for the crossings in Laboratory E."""
import numpy as np, pandas as pd
raw = pd.read_csv("applications/data/mpemba-raw.csv")
raw["dephased"] = raw.purity - raw.coherence
def asymmetry(p, q):        # logarithm of the ratio of averages, nats
    return np.log(p.sum(axis=0) / q.sum(axis=0))
print("alpha prep   from  D(0.3pi)-D(0.4pi) at t=10")
for (alpha, prep), g in raw.groupby(["alpha", "preparation"]):
    wide = g.pivot_table(index="seed", columns=["theta_pi", "t"],
                         values=["purity", "dephased"])
    p3, q3 = wide.purity[0.3].values, wide.dephased[0.3].values
    p4, q4 = wide.purity[0.4].values, wide.dephased[0.4].values
    diff = asymmetry(p3, q3) - asymmetry(p4, q4)
    n = len(p3)             # delete one geometry at a time, all t at once
    loo = np.array([asymmetry(p3[k], q3[k]) - asymmetry(p4[k], q4[k])
                    for k in ~np.eye(n, dtype=bool)])
    se = np.sqrt((n - 1) * ((loo - loo.mean(axis=0)) ** 2).mean(axis=0))
    ok = diff > 2 * se
    start = next((t for t in range(1, 21) if ok[t:].all()), "none")
    print(f"{alpha:5} {prep:5} {start:>5}  "
          f"{diff[10]:+.4f} +- {se[10]:.4f}")
