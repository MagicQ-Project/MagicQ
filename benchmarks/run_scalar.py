"""Run matched scalar-fourth-moment timing cells in fresh processes, in fixed shuffled order.

Example: python3 benchmarks/run_scalar.py ./build/magicq_scalar_bench results/m4 external
Each case receives one untimed warmup and seven timed samples by default. The
elapsed value is per call, including all work to produce F from a prepared
state vector or density matrix. Qiskit and NumPy include construction of a
density matrix if their pure-state algorithm requires one. Command startup,
input preparation, and optional Pauli-label / index setup are outside the timer.
The RSS column is the peak of the whole child process including its runtime.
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
import struct
import subprocess
import sys
from importlib.metadata import PackageNotFoundError,version

HERE=Path(__file__).resolve().parent
VARS=("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","GOTO_NUM_THREADS","MKL_NUM_THREADS",
      "VECLIB_MAXIMUM_THREADS","BLIS_NUM_THREADS","NUMEXPR_NUM_THREADS","RAYON_NUM_THREADS")

def fixture(root,n):
    # CPython's Random.random uses a specified compatible sequence for a given seed.
    rng=random.Random(11003+n)
    path=root / f"input-{n}.bin"
    with path.open("wb") as stream:
        for _ in range(2):
            v=[(2*rng.random()-1,2*rng.random()-1) for _ in range(1<<n)]
            norm=math.sqrt(math.fsum(x*x+y*y for x,y in v))
            for x,y in v: stream.write(struct.pack("<dd",x/norm,y/norm))
    return path,hashlib.sha256(path.read_bytes()).hexdigest()

def methods(suite):
    if suite == "smoke":
        for kind in ("pure","mixed"):
            for backend in ("scalar","moments","numpy_tpd","numpy_xor8","qiskit_tpd","qiskit_expect"):
                yield kind,4,backend,1
    elif suite == "long-xor":
        for n in (14, 16):
            for workers in (1, 4):
                for backend in ("scalar", "numpy_xor64"):
                    yield "pure", n, backend, workers
    elif suite == "ablation":
        for kind,grid in [("pure",(7,9,11,12,14)),("mixed",(7,9,10,11))]:
            for n in grid:
                for backend in ("moments","radix2","radix4","radix8","blocked4","scalar"):
                    for t in ([1,4] if backend in ("moments","scalar") else [1]):
                        yield kind,n,backend,t
    else:
        for kind in ("pure","mixed"):
            for n in (3,5,7,8,9,10):
                for t in (1,4):
                    for backend in ("scalar","numpy_tpd","numpy_xor8","numpy_xor64","numpy_xor256","qiskit_tpd"):
                        yield kind,n,backend,t
                if n <= 5: yield kind,n,"qiskit_expect",1
        for t in (1,4):
            for name in ("scalar","numpy_xor64"):
                yield "pure",12,name,t

def metadata(root,label,threads):
    versions={}
    for pkg in ("numpy","scipy","qiskit","rustworkx","threadpoolctl"):
        try: versions[pkg]=version(pkg)
        except PackageNotFoundError: versions[pkg]=None
    cpu=platform.processor()
    if sys.platform=="darwin":
        probe=subprocess.run(["sysctl","-n","machdep.cpu.brand_string"],capture_output=True,text=True)
        cpu=probe.stdout.strip() or os.environ.get("MAGICQ_CPU_MODEL",cpu)
    elif Path("/proc/cpuinfo").exists():
        cpu=next((line.split(":",1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                  if line.startswith("model name")),cpu)
    compiler=os.environ.get("CXX","c++")
    details=dict(label=label,os=platform.platform(),cpu=cpu,python=sys.version.split()[0],
                 packages=versions, compiler=subprocess.check_output([compiler,"--version"],text=True).splitlines()[0],
                 linux_affinity=sorted(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else None,
                 slurm_job_id=os.getenv("SLURM_JOB_ID"),thread_limits=list(VARS),
                 per_cell_threads=threads, timer="steady_clock/perf_counter",input_dtype="little-endian complex128")
    (root/"environment.json").write_text(json.dumps(details,indent=2)+"\n")

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("executable",type=Path)
    ap.add_argument("dest",type=Path)
    ap.add_argument("suite",choices=["smoke","external","ablation","long-xor"])
    ap.add_argument("--order-seed",type=int,default=32061)
    ap.add_argument("--rounds",type=int,default=7)
    ap.add_argument("--label",default=platform.system()+"-"+platform.machine())
    a=ap.parse_args()
    if a.rounds < 1: ap.error("positive repeat count required")
    root=a.dest.resolve()
    root.mkdir(parents=True,exist_ok=True)
    work=root/"cells"
    work.mkdir(exist_ok=True)
    jobs=list(methods(a.suite))
    random.Random(a.order_seed).shuffle(jobs)
    fixtures={n:fixture(root,n) for n in {v[1] for v in jobs}}
    metadata(root,a.label,sorted({v[3] for v in jobs}))
    manifest = root / "environment.json"
    info = json.loads(manifest.read_text())
    info.update(suite=a.suite, order_seed=a.order_seed, rounds=a.rounds)
    manifest.write_text(json.dumps(info, indent=2) + "\n")
    data=[]
    for index,(kind,n,method,t) in enumerate(jobs,1):
        file,sha=fixtures[n]
        if method.startswith(("numpy","qiskit")):
            cmd=[sys.executable,str(HERE/"python_scalar.py"),method,kind,str(n),str(t),str(a.rounds),str(file)]
        else:
            cmd=[str(a.executable.resolve()),method,kind,str(n),str(t),str(a.rounds),str(file)]
        env={**os.environ,**{v:str(t) for v in VARS},"QISKIT_PARALLEL":"TRUE" if t>1 else "FALSE"}
        if hasattr(os,"sched_getaffinity"):
            allowed=sorted(os.sched_getaffinity(0))
            if len(allowed)<t: raise RuntimeError("Thread request exceeds CPU affinity")
            # taskset restricts the entire fresh child, including native Rust/BLAS threads.
            cmd=["taskset","-c",",".join(map(str,allowed[:t])),*cmd]
        out=subprocess.run(cmd,env=env,capture_output=True,text=True)
        if out.returncode:
            raise RuntimeError(f"{method}/{kind}/{n}/{t}: {out.stderr[-2400:]} {out.stdout[-400:]}")
        rows=list(csv.DictReader(io.StringIO(out.stdout)))
        if len(rows)!=a.rounds or any(int(row["batch"])<1 for row in rows):
            raise ValueError(f"Bad repeat count for {cmd}: {out.stdout[:400]}")
        (work/f"{kind}-{n}-{method}-{t}.csv").write_text(out.stdout)
        for row in rows: row.update(machine=a.label,input_sha256=sha)
        data+=rows
        if index%20==0: print(f"{a.suite} {index}/{len(jobs)}",flush=True)
    values={}
    for row in data:
        key=(row["representation"],row["n"],row["input_sha256"])
        f=float(row["fourth"])
        ref=values.setdefault(key,f)
        if not math.isclose(f,ref,abs_tol=0.,rel_tol=1e-10) or f<=0:
            raise ValueError(f"{row['backend']} disagrees at {key}: {f} versus {ref}")
    with (root/"timings.csv").open("w",newline="") as stream:
        table=csv.DictWriter(stream,fieldnames=list(data[0]),lineterminator="\n")
        table.writeheader()
        table.writerows(data)
    print(f"{len(data)} measured rows verified",flush=True)

if __name__=="__main__":
    main()
