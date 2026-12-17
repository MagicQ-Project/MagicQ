"""Match pure-state SRE2 in MagicQ and HadaMAG on one CPU worker.

    python paired.py /path/to/magicq_scalar_bench /path/to/HadaMAG.jl > timings.csv

Requires the HadaMAG 0.1.0 source and the Julia manifest distributed with
the MagicQ benchmark. Install this Julia project before running the script.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import math
import os
import random
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

BENCHMARKS = Path(__file__).resolve().parents[4]
SOURCE_SHA = "fa089cc03ceae75b60b50cc004aebe52c4180e203c5143dd2d893df956d25a6c"


def check_project(project):
    # HadaMAG commit 68309e74b567c0ee71b80655153c09121c6dfd4e.
    digest = hashlib.sha256()
    for p in [project / "Project.toml", *sorted((project / "src").rglob("*.jl"))]:
        digest.update(p.relative_to(project).as_posix().encode() + b"\0" + p.read_bytes() + b"\0")
    if digest.hexdigest() != SOURCE_SHA:
        raise ValueError("HadaMAG source differs from the benchmark checkout")
    if (project / "Manifest.toml").read_bytes() != (
        BENCHMARKS / "hadamag-manifest.toml"
    ).read_bytes():
        raise ValueError("HadaMAG manifest differs from the benchmark manifest")


def fixture(path, n, seed):
    rng = random.Random(104729 * n + seed)
    with path.open("wb") as f:
        # Both existing drivers expect two vectors and use only the first.
        for _ in range(2):
            amps = [(rng.gauss(0, 1), rng.gauss(0, 1)) for _ in range(1 << n)]
            norm = math.sqrt(math.fsum(x * x + y * y for x, y in amps))
            for x, y in amps:
                f.write(struct.pack("<dd", x / norm, y / norm))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def paired(args, path, n, seed):
    digest = fixture(path, n, seed)
    native = [args.native, "sre2", "pure", str(n), "1", str(args.repeats), path]
    julia = [
        args.julia,
        "--startup-file=no",
        "--threads=1,0",
        f"--project={args.project}",
        Path(__file__).with_name("single.jl") if args.repeats == 1 else BENCHMARKS / "hadamag.jl",
        path,
        str(n),
        str(args.repeats),
    ]
    first = (n // 2 + seed) % 2 == 0
    records = {}
    for run_native in (first, not first):
        cmd = native if run_native else julia
        p = subprocess.run(cmd, text=True, capture_output=True, check=False)
        if p.returncode:
            raise RuntimeError(f"benchmark failed with status {p.returncode}\n{p.stderr}")
        if not run_native:
            info = next(line for line in p.stderr.splitlines() if line.startswith("HadaMAG "))
            package, runtime, transform, fingerprint = info.split(" / ")
            if fingerprint != "SHA256 " + digest or package != "HadaMAG 0.1.0":
                raise RuntimeError("unmatched HadaMAG version or input hash")
        rows = list(csv.DictReader(io.StringIO(p.stdout)))
        if len(rows) != args.repeats or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise RuntimeError("inconsistent row count or input fixture")
        records[run_native] = rows
    for rep, (m, h) in enumerate(zip(records[True], records[False]), 1):
        for row, name in ((m, "magicq_sre2"), (h, "hadamag_serial")):
            if (
                row["backend"] != name
                or row["representation"] != "pure"
                or int(row["threads"]) != 1
                or int(row["n"]) != n
                or int(row["repeat"]) != rep
                or not 0 < float(row["seconds"]) < math.inf
            ):
                raise RuntimeError("wrong method, inputs or timing")
        m2, h2 = (-math.log2(float(r["fourth"])) for r in (m, h))
        err = abs(m2 - h2)
        if not err <= 1e-10 or not 0 <= float(h["lost_norm"]) < 1e-9:
            raise RuntimeError(f"failed accuracy check at n={n}, seed={seed}")
        yield dict(
            n=n,
            seed=seed,
            repeat=rep,
            input_sha256=digest,
            julia=runtime.split()[1],
            hadamag=package.split()[1],
            transform=transform,
            threads=1,
            first="magicq" if first else "hadamag",
            magicq_batch=m["batch"],
            hadamag_batch=h["batch"],
            magicq_s=m["seconds"],
            hadamag_s=h["seconds"],
            magicq_sre2=m2,
            hadamag_sre2=h2,
            abs_error_bits=err,
            hadamag_lost_norm=h["lost_norm"],
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("native", type=Path)
    ap.add_argument("project", type=Path)
    ap.add_argument("--julia", default="julia")
    ap.add_argument("--qubits", type=int, nargs="+", default=[8, 10, 12, 14])
    ap.add_argument("--seeds", type=int, nargs="+", default=[9510, 9511, 9512, 9513, 9514])
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args()
    if not 1 <= min(args.qubits) <= max(args.qubits) <= 18 or args.repeats < 1:
        ap.error("use 1 to 18 qubits and at least one repeat")
    args.native = args.native.resolve()
    args.project = args.project.resolve()
    check_project(args.project)
    for key in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "GOTO_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "BLIS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "RAYON_NUM_THREADS",
        "JULIA_NUM_PRECOMPILE_TASKS",
    ):
        os.environ[key] = "1"
    writer = None
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "input.bin"
        for n in args.qubits:
            for seed in args.seeds:
                for row in paired(args, path, n, seed):
                    if writer is None:
                        writer = csv.DictWriter(
                            sys.stdout, fieldnames=list(row), lineterminator="\n"
                        )
                        writer.writeheader()
                    writer.writerow(row)
                    sys.stdout.flush()


if __name__ == "__main__":
    main()
