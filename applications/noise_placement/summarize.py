"""Compare both terminal channels against interleaving by paired circuit bootstrap."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
from itertools import product
from pathlib import Path

import numpy as np

from simulate import CHANNELS, COHORT, DEPTHS, FIELDNAMES, N, RATES, check, seeds, write_csv

METHODS = ("interleaved", "cumulative", "calibrated")
REGIONS = [(i, length) for length in range(1, N + 1) for i in range(N + 1 - length)]
REPS = 5000
BOOT_SEED = 58113


def read(out):
    meta = json.loads((out / "environment.json").read_text())
    check(meta["n"] == N, "wrong circuit size for this study")
    check(COHORT[meta["split"]] == tuple(meta["held_out"]), "wrong seed cohort")
    csv_bytes = gzip.decompress((out / "intervals.csv.gz").read_bytes())
    check(hashlib.sha256(csv_bytes).hexdigest() == meta["intervals_csv_sha256"], "corrupt CSV")
    table = csv.DictReader(io.StringIO(csv_bytes.decode()))
    check(tuple(table.fieldnames) == FIELDNAMES, "wrong columns")
    data = {}
    for row in table:
        key = (
            row["channel"],
            float(row["p"]),
            int(row["depth"]),
            row["path"],
            int(row["seed"]),
            int(row["start"]),
            int(row["length"]),
        )
        check(key not in data, f"duplicate {key}")
        data[key] = [float(row[field]) if row[field] else np.nan for field in FIELDNAMES[7:]]
    batches = {}
    for config in product(CHANNELS, RATES, DEPTHS, METHODS):
        x = np.array(
            [
                [data.pop((*config, seed, *region)) for region in REGIONS]
                for seed in seeds(meta["split"])
            ]
        )
        check(np.isfinite(x[:, :, [0, 1, 2, 4, 5]]).all(), "invalid measurements")
        check(
            (
                np.isfinite(x[:, :, 6]) == np.array([length <= 3 for _, length in REGIONS])[None, :]
            ).all(),
            "invalid robustness coverage",
        )
        batches[config] = x
    check(not data, "unexpected rows")
    return meta, batches


def avg(x):
    return x.mean(axis=1)


def scores(a, b):
    """Per-circuit statistics on all intervals of a fixed set of lengths."""
    result = {
        "purity_difference": avg(b[:, :, 0] - a[:, :, 0]),
        "purity_abs_difference": avg(abs(b[:, :, 0] - a[:, :, 0])),
        "w2_abs_difference": avg(abs(b[:, :, 2] - a[:, :, 2])),
        "w2_disagreement": avg((a[:, :, 2] > 1e-8) != (b[:, :, 2] > 1e-8)),
        "interleaved_w2_positive": avg(a[:, :, 2] > 1e-8),
        "interleaved_projection_positive": avg(a[:, :, 5] > 1e-8),
        "interleaved_projection_success": avg(a[:, :, 4]),
    }
    valid = np.isfinite(a[:, :, 3]) & np.isfinite(b[:, :, 3])
    result["filtered_available"] = avg(valid)
    result["filtered_abs_difference"] = np.where(valid, abs(b[:, :, 3] - a[:, :, 3]), 0.0).sum(
        axis=1
    ) / np.maximum(1, valid.sum(axis=1))
    result["interleaved_filtered_positive"] = avg(a[:, :, 3] > 1e-8)
    result["projection_only"] = avg(
        (a[:, :, 5] > 1e-8) & (a[:, :, 2] <= 1e-8) & (a[:, :, 3] <= 1e-8)
    )
    if not np.isfinite(a[:, :, 6]).all():
        return result
    x, y = a[:, :, 6], b[:, :, 6]
    free_x, free_y = (x <= 1 + 1e-10), (y <= 1 + 1e-10)
    nonfree_x, nonfree_y = (x > 1 + 1e-6), (y > 1 + 1e-6)
    forward, backward = nonfree_x & free_y, nonfree_y & free_x
    result.update(
        {
            "disagreement": avg(forward | backward),
            "interleaved_only": avg(forward),
            "terminal_only": avg(backward),
            "unresolved": avg(~((free_x | nonfree_x) & (free_y | nonfree_y))),
            "interleaved_magic": avg(nonfree_x),
            "terminal_magic": avg(nonfree_y),
            "robustness_abs_difference": avg(abs(y - x)),
            "interleaved_magic_w2_missed": avg(nonfree_x & (a[:, :, 2] <= 1e-8)),
        }
    )
    return result


def main(out):
    meta, rows = read(out)
    seed_list = list(seeds(meta["split"]))
    count = len(seed_list)
    rng = np.random.Generator(np.random.PCG64(BOOT_SEED))
    indexes = rng.integers(count, size=(REPS, count))
    summary, raw = [], []
    pooled = {method: [] for method in METHODS[1:]}
    pooled_long = {method: [] for method in METHODS[1:]}
    long_label = f"4-{N}"
    subsets = {"1-3": (1, 2, 3), "1": (1,), "2": (2,), "3": (3,), long_label: range(4, N + 1)}

    def summarize(config, metric, values):
        distribution = values[indexes].mean(axis=1)
        lo, hi = np.percentile(distribution, (2.5, 97.5))
        summary.append((*config, metric, values.mean(), lo, hi))

    for channel, p, depth, method in product(CHANNELS, RATES, DEPTHS, METHODS[1:]):
        base = rows[channel, p, depth, "interleaved"]
        trial = rows[channel, p, depth, method]
        for label, lengths in subsets.items():
            mask = [ell in lengths for _, ell in REGIONS]
            config = (channel, p, depth, method, label)
            metrics = scores(base[:, mask], trial[:, mask])
            for metric, values in metrics.items():
                summarize(config, metric, values)
            if label == long_label:
                pooled_long[method].append(metrics)
            if label == "1-3":
                pooled[method].append(metrics)
                for i, seed in enumerate(seed_list):
                    raw.append((*config, seed, *(values[i] for values in metrics.values())))
    rate_label = "both" if len(RATES) > 1 else RATES[0]
    for method, ensemble in pooled.items():
        for metric in ensemble[0]:
            values = np.mean([item[metric] for item in ensemble], axis=0)
            summarize(("pooled", rate_label, "all", method, "1-3"), metric, values)
        print(method, "pooled across channels, rates, depths")
        for row in summary:
            if (
                row[0] == "pooled"
                and row[3] == method
                and row[5] in ("disagreement", "interleaved_only", "terminal_only", "unresolved")
            ):
                print(f"{row[5]:>20}  {row[6]:.6f} [{row[7]:.6f}, {row[8]:.6f}]")
    for method, ensemble in pooled_long.items():
        for metric in ensemble[0]:
            values = np.mean([item[metric] for item in ensemble], axis=0)
            summarize(("pooled", rate_label, "all", method, long_label), metric, values)
    delta = np.mean(
        [
            a["disagreement"] - b["disagreement"]
            for a, b in zip(pooled["calibrated"], pooled["cumulative"])
        ],
        axis=0,
    )
    summarize(
        ("pooled", rate_label, "all", "calibrated_minus_cumulative", "1-3"), "disagreement", delta
    )
    layout = ("channel", "p", "depth", "path", "length")
    write_csv(out / "summary.csv", (*layout, "metric", "estimate", "lower", "upper"), summary)
    write_csv(out / "per_circuit.csv", (*layout, "seed", *pooled[METHODS[1]][0]), raw)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    main(parser.parse_args().path)
