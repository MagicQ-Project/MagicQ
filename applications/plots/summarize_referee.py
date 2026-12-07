"""Recompute the numerical controls added during the internal CPC review.

The reference CSVs are digitized from Haug & Tarabunga, arXiv:2504.18098v1.
Every tested circuit layout is retained. Half-ensemble estimates partition the
same preassigned seeds; their spread is diagnostic and is not a confidence bound.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"


def critical(folder):
    raw = pd.read_csv(folder / "referee-critical03.csv")
    source = pd.read_csv(folder / "reference-mixed-prefix03.csv")
    source = source[(source.panel == "a") & (source.n == 80) & (source.h == 1)]
    previous = pd.read_csv(folder / "mixed-critical03.csv")
    previous = previous[(previous.n == 80) & (previous.cap == 8) & (previous.h == 1)]
    controls = []
    for cap, data in [(8, previous), (10, raw)]:
        if (
            set(data.n) != {80}
            or set(data.cap) != {cap}
            or set(data.h) != {1}
            or set(data.method) != {"replica"}
            or not np.allclose(data.parity, 1, rtol=0, atol=1e-5)
        ):
            raise ValueError(f"wrong state or method for cap {cap}")
        merged = data.merge(source, on=["n", "h", "ell"], validate="one_to_one").sort_values("ell")
        if merged.ell.tolist() != list(range(1, 81)):
            raise ValueError("incomplete critical scan")
        residual = merged.w2_nats - merged.published_w2_nats
        middle = merged[merged.ell == 40].iloc[0]
        controls.append(
            dict(
                n=80,
                h=1,
                cap=cap,
                vertices=len(merged),
                rms_nats=np.sqrt(np.mean(residual**2)),
                max_abs_nats=np.max(abs(residual)),
                half_nats=middle.w2_nats,
                published_half_nats=middle.published_w2_nats,
                mean_signed_nats=np.mean(residual),
                peak_bond=merged.bond.max(),
                energy=middle.energy,
                dmrg_residual=middle.residual,
                discarded=middle.discarded,
            )
        )
    return pd.DataFrame(controls)


def noisy(folder):
    raw = pd.read_csv(folder / "referee-layouts03.csv")
    ref = pd.read_csv(folder / "reference-mixed-noisy03.csv")
    keys = ["n", "boundary", "initial", "first", "order"]
    totals = []
    for labels, group in raw.groupby(keys):
        if set(group.seed) != set(range(14701, 14717)) or group.duplicated(["seed", "depth"]).any():
            raise ValueError(f"incomplete layout ensemble {labels}")
        if np.any(group.p != 0.002):
            raise ValueError("wrong local noise")
        target = ref[ref.n == labels[0]].set_index("depth").published_filtered_w3_nats
        for region, depths in [("rise", list(range(1, 13))), ("late", list(range(14, 25, 2)))]:
            series = group.pivot(index="seed", columns="depth", values="filtered_w3_nats")[depths]
            if series.isna().any().any():
                raise ValueError("missing timepoint or undefined filtered witness")
            observed = series.mean()
            expected = target.loc[depths]
            differences = observed - expected
            peak = observed.idxmax()
            row = dict(zip(keys, labels))
            row.update(
                region=region,
                geometries=len(series),
                points=len(depths),
                rms_nats=np.sqrt((differences**2).mean()),
                mean_signed_nats=differences.mean(),
                max_abs_nats=abs(differences).max(),
                peak_depth=peak,
                peak_nats=observed.loc[peak],
                peak_se_nats=series[peak].sem(),
                published_peak_nats=expected.max(),
                published_peak_depth=expected.idxmax(),
            )
            for i, part in enumerate((series.iloc[:8], series.iloc[8:]), 1):
                row[f"rms_split{i}_nats"] = np.sqrt(((part.mean() - expected) ** 2).mean())
            totals.append(row)
    if len(totals) != 64:
        raise ValueError("expected two sizes, sixteen layouts and two depth windows")
    return pd.DataFrame(totals)


def brickwork(folder):
    data = pd.read_csv(folder / "referee-brickwork03.csv")
    if (
        set(data["mode"]) != {"brickwork"}
        or not (data.n == data.depth).all()
        or data.duplicated(["n", "parameter", "seed"]).any()
        or len(data) != 18
    ):
        raise ValueError("incomplete random Clifford scan")
    c = np.cos(np.pi * data.parameter) ** 2
    sine = np.sin(np.pi * data.parameter) ** 2
    m1 = -0.5 * (c * np.log(c) + sine * np.log(sine))
    m2 = -np.log((1 + c * c + sine * sine) / 2)
    if not np.allclose(data.exact_m1, m1, rtol=0, atol=1e-14) or not np.allclose(
        data.exact_m2, m2, rtol=0, atol=1e-14
    ):
        raise ValueError("wrong independent phase-state reference")
    data["m1_delta_nats_per_site"] = data.m1 - m1
    data["m2_delta_nats_per_site"] = data.m2 - m2
    data["m1_delta_in_se"] = (data.m1 - m1) / data.m1_se
    data["m2_delta_in_conditional_se"] = (data.m2 - m2) / data.m2_se
    data["analytic_m2_in_hoeffding"] = (data.m2_lower95 <= m2) & (m2 <= data.m2_upper95)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("studies", nargs="*", choices=["critical", "noisy", "brickwork"])
    args = parser.parse_args()
    for name in args.studies or ["critical", "noisy", "brickwork"]:
        summary = {"critical": critical, "noisy": noisy, "brickwork": brickwork}[name](args.data)
        output = args.data / f"referee-{name}-summary03.csv"
        summary.to_csv(output, index=False)
        print(f"{output.name}: {len(summary)} rows")
