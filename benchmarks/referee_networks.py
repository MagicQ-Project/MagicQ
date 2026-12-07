"""Measure public Pauli sampling and exact prefix contraction in fresh CPU processes.

The chain length stays fixed. The sampling states have known centre Schmidt
rank 2**pairs. Each contraction uses the same depth-seven preparation at the
specified truncation cap. Peak resident memory includes state preparation and
the C++ runtime. Each timer encloses the indicated public call.
"""

import argparse
import csv
import io
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile


def measured_process(command):
    with tempfile.TemporaryFile(mode="w+") as capture:
        with subprocess.Popen(command, stdout=capture, text=True) as child:
            _, status, usage = os.wait4(child.pid, 0)
            child.returncode = os.waitstatus_to_exitcode(status)
            if child.returncode:
                raise subprocess.CalledProcessError(child.returncode, command)
        capture.seek(0)
        result = list(csv.DictReader(io.StringIO(capture.read())))
    return result, usage.ru_maxrss / (2**20 if sys.platform == "darwin" else 1024)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("build", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--machine", required=True)
    ap.add_argument("--pilot", action="store_true")
    args = ap.parse_args()
    root = args.build.resolve()
    n = 12 if args.pilot else 24
    shapes = [("sample", p) for p in ([2] if args.pilot else range(1, 7))]
    shapes += [("replica", c) for c in ([3] if args.pilot else range(2, 8))]
    cells = [(method, k, r) for method, k in shapes for r in range(1, 2 if args.pilot else 4)]
    random.Random(74191).shuffle(cells)
    records = []
    for method, parameter, trial in cells:
        if method == "sample":
            draws = 64 if args.pilot else 1024
            cmd = [
                root / "magicq_tn_control",
                "phase-timing",
                str(n),
                str(parameter),
                str(draws),
                str(26173 + trial),
            ]
            batch, rss = measured_process(cmd)
            row = batch[0]
            bond = int(row["centre_bond"])
            if bond != 1 << parameter or float(row["max_roundoff"]) > 1e-7:
                raise ValueError("sampling state failed its Clifford check")
            seconds = float(row["seconds"])
            mpo_bond = ""
        else:
            draws = 0
            batch, rss = measured_process(
                [root / "magicq_mixed_prefix_bench", str(n), str(parameter), "1"]
            )
            row = batch[0]
            bond, mpo_bond = parameter, int(row["peak_mpo_bond"])
            if mpo_bond != bond * bond or float(row["block4_error"]) > 2e-10:
                raise ValueError("density replica failed its independent matrix check")
            seconds = float(row["seconds"])
        if len(batch) != 1 or seconds <= 0:
            raise ValueError(f"invalid timed row for {method} {parameter}")
        records.append(
            dict(
                machine=args.machine,
                task=method,
                sites=n,
                trial=trial,
                pure_bond=bond,
                mpo_bond=mpo_bond,
                shots=draws,
                seconds=seconds,
                peak_rss_mib=rss,
                seconds_per_string=seconds / draws if draws else "",
            )
        )
        print(method, parameter, trial, f"{seconds:.5g} s", flush=True)
    with args.output.open("w", newline="") as out:
        table = csv.DictWriter(out, fieldnames=records[0], lineterminator="\n")
        table.writeheader()
        table.writerows(records)


if __name__ == "__main__":
    main()
