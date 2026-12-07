"""Compare complete complex block density matrices and wall times of two CPU MPS backends."""
import argparse
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
from importlib.metadata import version

import numpy as np
from run_scalar import VARS, metadata

HERE=Path(__file__).resolve().parent


def fixture(root,n,layers):
    rng=random.Random(61973+n)
    lines=[f"{n} {layers}"]
    for layer in range(layers):
        for q in range(n):
            for gate in ("rx","rz"):
                lines.append(f"{gate} {q} {rng.uniform(-math.pi,math.pi):.17g}")
        for q in range(layer%2,n-1,2):
            lines.append(f"cx {q} {q+1}")
    path=root/f"circuit-{n}-{layers}.txt"
    path.write_text("\n".join(lines)+"\n",encoding="ascii")
    return path,hashlib.sha256(path.read_bytes()).hexdigest()


def exact_block(gates, length):
    """All basis amplitudes, with site zero the least significant bit."""
    from qiskit.quantum_info import Statevector
    from mps_aer import load_circuit

    vector = Statevector.from_instruction(load_circuit(gates)).data.reshape(-1, 1 << length)
    return vector.T @ vector.conj()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("executable",type=Path)
    ap.add_argument("dest",type=Path)
    ap.add_argument("--previous",type=Path,help="same driver linked against the v0.2.0 tagged library")
    ap.add_argument("--label",default="MPS_CPU")
    ap.add_argument("--rounds",type=int,default=7)
    ap.add_argument("--smoke",action="store_true")
    ap.add_argument("--deep",action="store_true",help="four-site marginals after active bond truncation at cap 64")
    ap.add_argument("--order-seed",type=int,default=73341)
    args=ap.parse_args()
    root=args.dest.resolve()
    root.mkdir(parents=True,exist_ok=True)
    metadata(root,args.label,[1])
    meta=json.loads((root/"environment.json").read_text())
    if args.deep and (args.smoke or args.previous):
        ap.error("--deep is a separate comparison of current simulators")
    cap, cutoff = (64, 0.) if args.deep else (128, 1e-13)
    meta.update(qiskit_aer=version("qiskit-aer"),cap=cap,cutoff=cutoff,clock="end-to-end in steady state",
                aer_options={"method":"matrix_product_state","precision":"double","max_parallel_threads":1,
                             "mps_omp_threads":1,"shots":1},seed=61973,order_seed=args.order_seed)
    (root/"environment.json").write_text(json.dumps(meta,indent=2)+"\n")
    shapes=[(8,4,3)] if args.smoke else [
        (n,depth,k) for n in (16,40,80,120) for depth in (4,8) for k in (4,7)]
    if args.deep:
        shapes = [(16, 14, 4), (18, 20, 4)]
    random.Random(args.order_seed).shuffle(shapes)
    results=[]
    env={**os.environ,**{v:"1" for v in VARS},"QISKIT_PARALLEL":"FALSE"}
    for n,layers,ell in shapes:
        gates,sha=fixture(root,n,layers)
        methods=[("magicq",[str(args.executable.resolve())]),("aer_mps",[sys.executable,str(HERE/"mps_aer.py")])]
        if args.previous and ((n<=40 and ell==4) or args.smoke):
            methods.append(("magicq_020",[str(args.previous.resolve())]))
        random.Random(n*101+layers*17+ell+(args.order_seed-73341)).shuffle(methods)
        matrices={}
        cell=[]
        for name,command in methods:
            output=root/f"rho-{name}-{n}-{layers}-{ell}.bin"
            cmd=command+[str(gates),str(ell),str(args.rounds),str(output)]
            if args.deep:
                cmd += [str(cap), str(cutoff)]
            if hasattr(os,"sched_getaffinity"):
                cmd=["taskset","-c",str(min(os.sched_getaffinity(0))),*cmd]
            run=subprocess.run(cmd,env=env,text=True,capture_output=True,check=True)
            rows=list(csv.DictReader(io.StringIO(run.stdout)))
            if len(rows)!=args.rounds or any(float(x["seconds"])<=0 for x in rows):
                raise ValueError(f"Bad repeat count for {name}")
            matrices[name]=np.fromfile(output,dtype=np.complex128).reshape(2**ell,2**ell)
            for row in rows: row.update(machine=args.label,backend=name,n=n,layers=layers,block=ell,input_sha256=sha)
            cell+=rows
        reference=matrices["aer_mps"]
        exact = exact_block(gates,ell) if args.deep else None
        if abs(np.trace(reference)-1)>5e-10 or np.max(np.abs(reference-reference.conj().T))>5e-10:
            raise ValueError("Reference marginal failed normalization or Hermiticity")
        for row in cell:
            delta=matrices[row["backend"]]-reference
            row.update(max_matrix_error=np.max(np.abs(delta)),frobenius_error=np.linalg.norm(delta))
            if args.deep:
                matrix = matrices[row["backend"]]
                if (abs(np.trace(matrix)-1)>5e-9 or np.max(np.abs(matrix-matrix.conj().T))>5e-9
                        or np.linalg.eigvalsh(matrix).min() < -5e-9):
                    raise ValueError(f"Nonphysical truncated output: {row}")
                row["frobenius_vs_exact"] = np.linalg.norm(matrix-exact)
            elif row["frobenius_error"]>2e-6:
                raise ValueError(f"Matrices disagree: {row}")
        results+=cell
        print(n,layers,ell,"verified",flush=True)
    with (root/"timings.csv").open("w",newline="") as out:
        writer=csv.DictWriter(out,fieldnames=results[0],lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)


if __name__=="__main__":
    main()
