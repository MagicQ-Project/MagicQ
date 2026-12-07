"""Compare exact pure-state M2 through the native MagicQ and official HadaMAG APIs.

python3 benchmarks/compare_hadamag.py build/magicq_scalar_bench PATH/TO/HadaMAG.jl OUT
Set JULIA_DEPOT_PATH to a depot with the benchmark environment already instantiated.
Each timed cell uses a fresh process, seven warmed samples and a common complex128 input.
Both APIs compute M2 in bits. The CSV encodes it as the fourth moment for comparison with
the other benchmark tables. HadaMAG also returns its lost-norm diagnostic.
"""
import argparse
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import random
import re
import shutil
import statistics
import subprocess
import sys
from run_scalar import fixture, VARS

HERE = Path(__file__).resolve().parent


def upstream_revision(project, supplied):
    """Support a regular checkout and an offline export of that exact checkout."""
    if supplied is not None and not re.fullmatch(r"[0-9a-f]{40}", supplied):
        raise ValueError("expected a full 40-character upstream Git revision")
    if (project / ".git").exists():
        revision = subprocess.check_output(
            ["git", "-C", str(project), "rev-parse", "HEAD"], text=True
        ).strip()
        if supplied is not None and supplied != revision:
            raise ValueError("recorded upstream revision differs from the checkout")
        return revision
    if supplied is None:
        raise ValueError("a Git archive requires --upstream-revision")
    return supplied


def cpu_description():
    if sys.platform == "darwin":
        command = ["sysctl", "-n", "machdep.cpu.brand_string"]
    elif sys.platform == "linux":
        with Path("/proc/cpuinfo").open() as stream:
            for line in stream:
                name, _, value = line.partition(":")
                if name.strip() == "model name":
                    return value.strip()
        return platform.machine()
    else:
        return platform.processor() or platform.machine()
    found = subprocess.run(command, text=True, capture_output=True)
    return found.stdout.strip() if found.returncode == 0 else platform.machine()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("native", type=Path)
    ap.add_argument("hadamag_project", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--julia", default="julia")
    ap.add_argument("--upstream-revision", help="required for an offline Git archive")
    ap.add_argument("--qubits", type=int,nargs="+", default=[6,8,10,12,14,16])
    ap.add_argument("--rounds", type=int, default=7)
    ap.add_argument("--order-seed", type=int, default=91247)
    a = ap.parse_args()
    if a.rounds < 3 or not a.qubits or any(n < 1 or n > 20 for n in a.qubits):
        ap.error("use at least three repeats and 1..20 qubits")
    project = a.hadamag_project.resolve()
    revision = upstream_revision(project, a.upstream_revision)
    native = a.native.resolve()
    out = a.output.resolve()
    out.mkdir(parents=True,exist_ok=True)
    julia = shutil.which(a.julia)
    if julia is None:
        ap.error("could not find the Julia executable")
    cells = [(method,n,t) for n in a.qubits for t in (1,4) for method in ("magicq","hadamag")]
    random.Random(a.order_seed).shuffle(cells)
    inputs = {n:fixture(out,n) for n in a.qubits}
    records, details, expected = [], set(), {}
    for method,n,t in cells:
        binary,digest = inputs[n]
        env = dict(os.environ)
        for name in VARS:
            env[name] = "1"
        if method == "magicq":
            cmd = [str(native),"sre2","pure",str(n),str(t),str(a.rounds),str(binary)]
        else:
            cmd = [julia,"--startup-file=no","--threads="+str(t)+",0","--project="+str(project),
                   str(HERE/"hadamag.jl"),str(binary),str(n),str(a.rounds)]
        if hasattr(os,"sched_getaffinity"):
            cpus = sorted(os.sched_getaffinity(0))
            if len(cpus)<t:
                raise ValueError("benchmark thread count exceeds CPU affinity")
            cmd = ["taskset","-c",",".join(map(str,cpus[:t])),*cmd]
        result = subprocess.run(cmd,text=True,capture_output=True,env=env)
        if result.returncode:
            raise RuntimeError(result.stderr[-2000:]+result.stdout[-300:])
        rows = list(csv.DictReader(io.StringIO(result.stdout)))
        if len(rows)!=a.rounds or [int(row["repeat"]) for row in rows] != list(range(1,a.rounds+1)):
            raise ValueError(f"missing repetitions for {(method,n,t)}")
        for row in rows:
            value = float(row["fourth"])
            if (not math.isclose(value,expected.setdefault(n,value),rel_tol=2e-10,abs_tol=0)
                    or int(row["threads"])!=t or float(row["seconds"])<=0):
                raise ValueError(f"numerical or bookkeeping disagreement at {(method,n,t)}")
            row.setdefault("lost_norm","")
            row["input_sha256"] = digest
            records.append(row)
        if method == "hadamag":
            reports = [line.rsplit(" / SHA256 ", 1) for line in result.stderr.splitlines()
                       if line.startswith("HadaMAG ") and " / SHA256 " in line]
            if len(reports) != 1 or reports[0][1] != digest:
                raise ValueError(f"HadaMAG read a different input fixture at N={n}")
            details.add(reports[0][0])
        print(f"{method} n={n} threads={t} median={statistics.median(float(row['seconds']) for row in rows):.5g} s",flush=True)
    records.sort(key=lambda x:(int(x["n"]),int(x["threads"]),x["backend"],int(x["repeat"])))
    with (out/"timings.csv").open("w",newline="") as stream:
        table = csv.DictWriter(stream,fieldnames=list(records[0]),lineterminator="\n")
        table.writeheader()
        table.writerows(records)
    manifest = project/"Manifest.toml"
    if len(details)!=1:
        raise ValueError(f"inconsistent HadaMAG backend metadata: {details}")
    metadata = dict(platform=platform.platform(),python=sys.version.split()[0],
                    cpu=cpu_description(),hadamag=sorted(details)[0],qubits=a.qubits,
                    worker_counts=[1,4],repeats=a.rounds,order_seed=a.order_seed,
                    slurm_job_id=os.getenv("SLURM_JOB_ID"),
                    upstream_commit=revision,
                    julia_manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
                    native_sha256=hashlib.sha256(native.read_bytes()).hexdigest(),
                    timer="steady_clock or time_ns, per complete warmed M2 call")
    (out/"environment.json").write_text(json.dumps(metadata,indent=2)+"\n")


if __name__=="__main__":
    main()
