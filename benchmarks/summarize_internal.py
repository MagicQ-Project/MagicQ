"""Reproduce the three-sweep density/amplitude and ordered/fused timing ratios."""

import csv
from collections import defaultdict
from math import isclose, isfinite
from pathlib import Path
from statistics import median

DATA = Path(__file__).resolve().parents[1] / "applications" / "data"


def read(paths, suite):
    groups = defaultdict(list)
    for path in paths:
        with path.open() as stream:
            for row in csv.DictReader(stream):
                if suite == "qutrit":
                    shape = (int(row["qutrits"]), 0)
                    stage = row["representation"]
                    value = float(row["mana_bits"])
                else:
                    shape = (int(row["n"]), int(row["pure_cap"]))
                    stage = row["stage"]
                    if stage not in ("ordered_loops", "fused_gemm"):
                        continue
                    value = float(row["full_w2_bits"])
                    if float(row["block4_error"]) >= 2e-10:
                        raise ValueError(f"wrong prefix at {path}, {shape}")
                groups[shape, stage].append((int(row["repeat"]), float(row["seconds"]), value))
    return groups


def process(platform, suite):
    base = DATA / f"cpu03-{platform}-{suite}.csv"
    more = DATA / "referee-timing" / platform
    stages = ("amplitudes", "via_density") if suite == "qutrit" else ("fused_gemm", "ordered_loops")
    trials = []
    for sweep in (1, 2, 3):
        if sweep == 1:
            paths = [base]
        elif suite == "qutrit":
            paths = [more / f"qutrit-{sweep}.csv"]
        else:
            paths = [more / f"prefix-{stage}-{sweep}.csv" for stage in stages]
        groups = read(paths, suite)
        if trials and groups.keys() != trials[0].keys():
            raise ValueError(f"inconsistent cells at {paths}")
        for cell, rows in groups.items():
            if sorted(r[0] for r in rows) != list(range(1, 8)):
                raise ValueError(f"wrong repeat set at {paths}, {cell}")
            if any(not (t > 0 and isfinite(t) and isfinite(v)) for _, t, v in rows):
                raise ValueError(f"invalid output at {paths}, {cell}")
        trials.append(groups)
    expected = 6 if suite == "qutrit" else 5
    shapes = sorted({shape for shape, _ in trials[0]})
    if len(shapes) != expected:
        raise ValueError(f"missing sizes in {base}")
    for shape in shapes:
        reference = trials[0][shape, stages[0]][0][2]
        ratios = []
        for groups in trials:
            times = []
            for stage in stages:
                rows = groups[shape, stage]
                if not all(isclose(reference, v, abs_tol=2e-9, rel_tol=1e-10) for _, _, v in rows):
                    raise ValueError(f"inconsistent value for {stage}, {shape}")
                times.append(median(t for _, t, _ in rows))
            ratios.append(times[1] / times[0])
        yield dict(platform=platform, suite=suite, sites=shape[0], cap=shape[1], denominator=stages[0],
                   numerator=stages[1], ratio_s1=ratios[0], ratio_s2=ratios[1], ratio_s3=ratios[2],
                   ratio_min=min(ratios), ratio_median=median(ratios), ratio_max=max(ratios))


def bond_costs(platform):
    path = DATA / f"referee-network-{platform}-03.csv"
    with path.open() as stream:
        groups = defaultdict(list)
        for row in csv.DictReader(stream):
            groups[row["task"], int(row["pure_bond"])].append(row)
    expected = {("sample", 2**power) for power in range(1, 7)}
    expected.update(("replica", chi) for chi in range(2, 8))
    if groups.keys() != expected:
        raise ValueError(f"incomplete network grid in {path}")
    for (task, chi), batch in sorted(groups.items()):
        if sorted(int(r["trial"]) for r in batch) != [1, 2, 3] or any(int(r["sites"]) != 24 for r in batch):
            raise ValueError(f"inconsistent chain or trials in {path}")
        seconds = [float(r["seconds"]) for r in batch]
        memory = [float(r["peak_rss_mib"]) for r in batch]
        if not all(isfinite(x) and x > 0 for x in seconds + memory):
            raise ValueError(f"invalid timing or memory in {path}")
        shots = 1024 if task == "sample" else 0
        if any(int(r["shots"]) != shots for r in batch):
            raise ValueError(f"inconsistent draw count in {path}")
        if task == "replica" and any(int(r["mpo_bond"]) != chi * chi for r in batch):
            raise ValueError(f"inconsistent MPO bond in {path}")
        yield dict(platform=platform, task=task, sites=24, pure_bond=chi, shots=shots,
                   min_s=min(seconds), median_s=median(seconds), max_s=max(seconds),
                   min_peak_rss_mib=min(memory), median_peak_rss_mib=median(memory),
                   max_peak_rss_mib=max(memory), median_s_per_string=median(seconds)/shots if shots else "")


def save(records, filename):
    with (DATA / filename).open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=records[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    records = [row for platform in ("m4", "amd") for suite in ("qutrit", "prefix")
               for row in process(platform, suite)]
    save(records, "cpu03-referee-internal-ranges.csv")
    costs = [row for platform in ("m4", "amd") for row in bond_costs(platform)]
    save(costs, "cpu03-referee-bond-cost.csv")
    print(f"Validated {len(records)} internal three-sweep comparisons")
    print(f"Validated {len(costs)} network timings and peak RSS measurements")
