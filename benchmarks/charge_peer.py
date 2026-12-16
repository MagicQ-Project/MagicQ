"""Single-thread U(1) TEBD, matching the open Néel quench in charge.cpp."""

import sys
import time

import numpy as np
import tenpy
from tenpy.algorithms.tebd import TEBDEngine
from tenpy.models.spins import SpinChain
from tenpy.networks.mps import MPS

n, steps, cap, reps = map(int, sys.argv[1:])
print(tenpy.__version__, np.__version__, file=sys.stderr)
model = SpinChain(dict(L=n, S=0.5, Jx=1.0, Jy=1.0, Jz=1.0, bc_MPS="finite", conserve="Sz"))
print("n,steps,cap,rep,seconds,bond,loss,sz,adjacent_sz")
for rep in range(reps + 1):
    psi = MPS.from_product_state(
        model.lat.mps_sites(), ["up", "down"] * (n // 2), bc="finite", dtype=complex
    )
    opt = dict(order=2, trunc_params=dict(chi_max=cap, svd_min=1e-14, trunc_cut=1e-6))
    start = time.perf_counter()
    engine = TEBDEngine(psi, model, opt)
    engine.prepare_evolve(0.125)
    loss = engine.evolve(steps, 0.125)
    elapsed = time.perf_counter() - start
    z = psi.expectation_value("Sz", sites=[n // 2 - 1, n // 2])
    print(n, steps, cap, rep, elapsed, max(psi.chi), loss.eps, z[1], z[0], sep=",", flush=True)
