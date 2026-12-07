"""Verify the two-CPU pure-state M2 comparison and regenerate its median/IQR table."""
import argparse
import csv
import itertools
import json
import math
from pathlib import Path
from statistics import median, quantiles

DEFAULT_DATA = Path(__file__).resolve().parents[1] / "applications" / "data"


def check_timings(folder, platform, reference):
    base = folder / f"cpu03-{platform}-hadamag"
    metadata = json.loads(base.with_suffix(".json").read_text())
    with base.with_suffix(".csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    count = metadata["repeats"]
    if count < 2:
        raise ValueError(f"at least two repetitions are needed for an IQR: {base}")
    by_cell = {}
    for row in rows:
        n, threads, rep = (int(row[key]) for key in ("n", "threads", "repeat"))
        key = (n, threads, row["backend"], rep)
        if key in by_cell or row["representation"] != "pure":
            raise ValueError(f"duplicate repetition or non-pure input: {key}")
        seconds = float(row["seconds"])
        moment = float(row["fourth"])
        if not (0 < seconds < math.inf and 0 < moment <= 1 and int(row["batch"]) >= 1):
            raise ValueError(f"invalid numerical output: {key}")
        digest, first = reference.setdefault(n, (row["input_sha256"], moment))
        if row["input_sha256"] != digest or not math.isclose(moment, first, rel_tol=2e-10, abs_tol=0.):
            raise ValueError(f"input fingerprint or fourth moment differs at {key} on {platform}")
        by_cell[key] = row

    output = []
    for n, threads in itertools.product(metadata["qubits"], metadata["worker_counts"]):
        peer = "hadamag_serial" if threads == 1 else "hadamag_threads"
        record = {"platform": platform, "n": n, "threads": threads, "repetitions": count}
        for name, backend in [("magicq", "magicq_sre2"), ("hadamag", peer)]:
            group = [by_cell.pop((n, threads, backend, rep)) for rep in range(1, count + 1)]
            seconds = [float(row["seconds"]) for row in group]
            q1, _, q3 = quantiles(seconds, n=4, method="inclusive")
            record.update({f"{name}_median_s": median(seconds), f"{name}_q1_s": q1,
                           f"{name}_q3_s": q3})
            if name == "hadamag":
                losses = [float(row["lost_norm"]) for row in group]
                if not all(math.isfinite(x) and abs(x) < 1e-9 for x in losses):
                    raise ValueError(f"unresolved lost norm at N={n} on {platform}")
                record["max_abs_lost_norm"] = max(map(abs, losses))
        record["peer_to_magicq"] = record["hadamag_median_s"] / record["magicq_median_s"]
        output.append(record)
    if by_cell:
        raise ValueError(f"unexpected measurement outside the declared grid: {next(iter(by_cell))}")
    return metadata, output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", nargs="?", type=Path, default=DEFAULT_DATA)
    folder = parser.parse_args().data
    reference = {}
    rows = []
    signature = None
    for platform in ("m4", "amd"):
        metadata, table = check_timings(folder, platform, reference)
        current = [metadata[k] for k in ("upstream_commit", "julia_manifest_sha256", "qubits",
                                          "worker_counts", "repeats")]
        if signature is not None and current != signature:
            raise ValueError("different upstream revision, environment or grid on the two platforms")
        signature = current
        rows.extend(table)
    out = folder / "cpu03-hadamag-summary.csv"
    with out.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} paired cells written to {out.name}")


if __name__ == "__main__":
    main()
