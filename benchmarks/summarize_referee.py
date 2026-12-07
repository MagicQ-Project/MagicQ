"""Validate the three independent timing sweeps and report the spread of paired ratios.

For every cell and fresh-process sweep the ratio is the peer's median time
divided by the MagicQ median. Its minimum and maximum across the three sweeps
are empirical ranges, not confidence bounds. Raw within-sweep repetitions,
input fingerprints and process settings are shipped in applications/data.
"""

import argparse
import csv
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import median

DATA = Path(__file__).resolve().parents[1] / "applications" / "data"
BASELINE = {"external": "external", "mps": "mps-release", "hadamag": "hadamag", "ablation": "ablation"}
NATIVE = {
    "external": "magicq_scalar",
    "long-xor": "magicq_scalar",
    "mps": "magicq",
    "deep": "magicq",
    "hadamag": "magicq_sre2",
    "ablation": "magicq_scalar",
}


def read_sweep(path, suite, reps):
    with path.open(newline="") as inp:
        rows = list(csv.DictReader(inp))
    cells = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if row["backend"] == "magicq_020":
            continue  # an archived-version ablation in the original sweep only
        label = row.get("representation", "mps")
        cell = (
            label,
            int(row["n"]),
            int(row.get("threads", 1)),
            int(row.get("layers", 0)),
            int(row.get("block", 0)),
            row["input_sha256"],
        )
        cells[cell][row["backend"]].append(row)
    summaries = {}
    for cell, backends in cells.items():
        native = backends[NATIVE[suite]]
        if not native:
            raise ValueError(f"missing native measurement in {path}, {cell}")
        for method, batch in backends.items():
            if sorted(int(r["repeat"]) for r in batch) != list(range(1, reps + 1)):
                raise ValueError(f"missing or duplicate repetition at {path} {cell} {method}")
            if not all(0 < float(r["seconds"]) < math.inf for r in batch):
                raise ValueError(f"invalid timing at {cell} {method}")
            if "fourth" in batch[0] and not all(
                math.isclose(float(r["fourth"]), float(native[0]["fourth"]), rel_tol=2e-10, abs_tol=0.0)
                for r in batch
            ):
                raise ValueError(f"different scalar at {path}, {cell}, {method}")
            if method != NATIVE[suite]:
                native_s = median(float(row["seconds"]) for row in native)
                peer_s = median(float(row["seconds"]) for row in batch)
                summaries[(*cell, method)] = (native_s, peer_s)
    if not summaries:
        raise ValueError(f"empty suite {path}")
    return summaries


def summarize(data, platforms, suites):
    records = []
    reference_inputs = {}
    for platform in platforms:
        for suite in suites:
            sweeps = []
            reps = 3 if suite == "long-xor" else 7
            for trial in (1, 2, 3):
                if trial == 1 and suite in BASELINE:
                    file = data / f"cpu03-{platform}-{BASELINE[suite]}.csv"
                else:
                    file = data / "referee-timing" / platform / f"{suite}-{trial}.csv"
                metadata = json.loads(file.with_suffix(".json").read_text())
                table = read_sweep(file, suite, reps)
                for key in table:
                    label, n, threads, layers, block, digest, _ = key
                    ident = (suite, label, n, layers, block)
                    if reference_inputs.setdefault(ident, digest) != digest:
                        raise ValueError(f"input changed in {file}, {ident}")
                if suite == "deep" and (metadata["cap"] != 64 or metadata["cutoff"] != 0):
                    raise ValueError(f"different truncation settings in {file}")
                if sweeps and table.keys() != sweeps[0].keys():
                    raise ValueError(f"different cell set in {file}")
                sweeps.append(table)
            for key in sorted(sweeps[0]):
                label, n, threads, layers, block, digest, method = key
                times = [sweep[key] for sweep in sweeps]
                ratios = [other / native for native, other in times]
                row = dict(
                    platform=platform,
                    suite=suite,
                    representation=label,
                    n=n,
                    threads=threads,
                    layers=layers,
                    block=block,
                    peer=method,
                    input_sha256=digest,
                    repeats_per_sweep=reps,
                )
                for trial, ((native, peer), ratio) in enumerate(zip(times, ratios), 1):
                    row.update(
                        {
                            f"native_median_s{trial}": native,
                            f"peer_median_s{trial}": peer,
                            f"peer_to_native_{trial}": ratio,
                        }
                    )
                row.update(ratio_min=min(ratios), ratio_median=median(ratios), ratio_max=max(ratios))
                records.append(row)
    return records


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--platforms", nargs="+", choices=["m4", "amd"], default=["m4", "amd"])
    ap.add_argument("--suites", nargs="+", choices=list(NATIVE), default=list(NATIVE))
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()
    rows = summarize(args.data, args.platforms, args.suites)
    path = args.output or args.data / "cpu03-referee-ranges.csv"
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} three-sweep comparisons to {path}")


if __name__ == "__main__":
    main()
