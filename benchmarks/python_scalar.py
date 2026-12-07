"""Python reference backends for the same scalar Pauli fourth moment as MagicQ.

Qiskit uses public SparsePauliOp.from_operator (tensorized Pauli decomposition,
Hantzko, Binkowski & Gupta, arXiv:2310.13421), or an explicit expectation loop.
Our NumPy baselines implement that block recursion or a batched, paired XOR-FWHT
(Huang et al., doi:10.1103/f7ss-6tl1). The input is identical binary complex128.
"""
import argparse
import csv
import itertools
import math
import resource
import sys
import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np

def fourth(values):
    v=values.reshape(-1)
    return float(np.einsum("i,i,i,i->", v,v,v,v, optimize=False))

def fwht(rows):
    n = rows.shape[-1]
    for h in (1 << i for i in range(n.bit_length()-1)):
        blocks = rows.reshape(-1,2,h)
        low, high = blocks[:,0,:], blocks[:,1,:]
        left = low.copy()
        np.add(left,high,out=low)
        np.subtract(left,high,out=high)
    return rows

def xor_backend(a, rho, tile, workers):
    d = len(a)
    half = np.arange(d//2, dtype=np.intp)
    conj = np.conjugate(a) if rho is None else None
    groups = []
    for i in range(d.bit_length()-1):
        pivot = 1 << i
        reps = (half & (pivot-1)) | ((half & ~(pivot-1)) << 1)
        for first in range(pivot,2*pivot,tile):
            groups.append((first,min(first+tile,2*pivot),reps))
    def transform_group(group):
        lo,hi,reps = group
        idx = np.arange(lo,hi,dtype=np.intp)[:,None] ^ reps
        rows = a[reps]*conj[idx] if rho is None else rho[reps,idx]
        fwht(rows)
        return 16*(fourth(rows.real) + fourth(rows.imag))
    pool = ThreadPoolExecutor(workers) if workers > 1 else None
    def run():
        diagonal = (np.square(a.real)+np.square(a.imag)) if rho is None else np.diag(rho).real.copy()
        base = fourth(fwht(diagonal))
        partial = map(transform_group,groups) if pool is None else pool.map(transform_group,groups)
        return (base+math.fsum(partial))/d
    return run

def tpd_backend(a, rho):
    d = len(a)
    def run():
        matrices = np.outer(a,a.conj()) if rho is None else rho
        side = d
        while side > 1:
            h = side//2
            old = matrices.reshape(-1,2,h,2,h)
            out = np.empty((len(old),4,h,h),dtype=matrices.dtype)
            a0,b,c,d0 = old[:,0,:,0,:],old[:,0,:,1,:],old[:,1,:,0,:],old[:,1,:,1,:]
            np.add(a0,d0,out=out[:,0])
            np.add(b,c,out=out[:,1])
            np.subtract(b,c,out=out[:,2])
            out[:,2] *= 1j
            np.subtract(a0,d0,out=out[:,3])
            matrices = out
            side = h
        return fourth(matrices.real)/d
    return run

def qiskit_backend(a, rho, method):
    from qiskit.quantum_info import DensityMatrix, Operator, Pauli, SparsePauliOp, Statevector
    n,d = len(a).bit_length()-1,len(a)
    state = Statevector(a) if rho is None else DensityMatrix(rho)
    if method == "qiskit_expect":
        words = [Pauli("".join(s)) for s in itertools.product("IXYZ", repeat=n)]
        def run():
            return math.fsum(float(state.expectation_value(p).real)**4 for p in words)/d
    else:
        def run():
            matrix = np.outer(a,a.conj()) if rho is None else rho
            coeffs = SparsePauliOp.from_operator(Operator(matrix),atol=0.,rtol=0.).coeffs
            return d**3*fourth(coeffs.real)
    return run

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("method", choices=["numpy_tpd","numpy_xor8","numpy_xor64","numpy_xor256","qiskit_tpd","qiskit_expect"])
    ap.add_argument("representation",choices=["pure","mixed"])
    ap.add_argument("n",type=int)
    ap.add_argument("threads",type=int)
    ap.add_argument("rounds",type=int)
    ap.add_argument("input")
    args=ap.parse_args()
    a,b = np.fromfile(args.input,dtype="<c16").reshape(2,1<<args.n)
    rho = None if args.representation=="pure" else .37*np.outer(a,a.conj())+.63*np.outer(b,b.conj())
    if args.method.startswith("qiskit"):
        run=qiskit_backend(a,rho,args.method)
    elif args.method=="numpy_tpd":
        run=tpd_backend(a,rho)
    else:
        run=xor_backend(a,rho,int(args.method[9:]),args.threads)
    start=time.perf_counter()
    reference=run()
    batch=max(1,min(256,int(.01/max(time.perf_counter()-start,1e-9))))
    w=csv.writer(sys.stdout,lineterminator="\n")
    w.writerow(["backend","representation","n","threads","repeat","batch","seconds","fourth","peak_rss_mib"])
    for j in range(1,args.rounds+1):
        start=time.perf_counter()
        v=math.fsum(run() for _ in range(batch))/batch
        elapsed=(time.perf_counter()-start)/batch
        if not np.isclose(v,reference,rtol=2e-12,atol=0.): raise ValueError("timing disagreement")
        rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1048576. if sys.platform=="darwin" else 1024.)
        w.writerow([args.method,args.representation,args.n,args.threads,j,batch,elapsed,v,rss])

if __name__=="__main__":
    main()
