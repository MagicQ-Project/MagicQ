"""Matched Sz-conserving XXZ sweeps on an open chain."""

import sys
import time

import numpy as np
import tenpy
from tenpy.algorithms import dmrg
from tenpy.algorithms.tdvp import TwoSiteTDVPEngine
from tenpy.models.spins import SpinChain
from tenpy.networks.mps import MPS

method = sys.argv[1]
n, cap, steps, reps = map(int, sys.argv[2:])
print(tenpy.__version__, np.__version__, file=sys.stderr)
print("method,n,cap,count,rep,seconds,energy,bond,sz,actual")
for k in range(reps + 1):
    t = time.perf_counter()
    model = SpinChain(dict(L=n, S=0.5, Jx=1.0, Jy=1.0, Jz=1.0, bc_MPS="finite", conserve="Sz"))
    psi = MPS.from_product_state(
        model.lat.mps_sites(), ["up", "down"] * (n // 2), bc="finite", dtype=complex
    )
    opts = dict(
        trunc_params=dict(chi_max=cap, trunc_cut=1e-6, svd_min=1.0e-14),
        lanczos_params=dict(N_max=24, P_tol=1e-10),
    )
    if method == "dmrg":
        data = dmrg.run(psi, model, dict(opts, mixer=False, max_sweeps=steps, max_E_err=1.0e-9))
        actual = len(data["sweep_statistics"]["E"])
    else:
        eng = TwoSiteTDVPEngine(psi, model, opts)
        eng.run_evolution(steps, 0.1)
        actual = steps
    elapsed = time.perf_counter() - t
    print(
        method,
        n,
        cap,
        steps,
        k,
        elapsed,
        model.H_MPO.expectation_value(psi),
        max(psi.chi),
        psi.expectation_value("Sz", sites=[n // 2])[0],
        actual,
        sep=",",
        flush=True,
    )
