"""Compare finite XXZ TEBD and measure the cost of importing an evolved TeNPy MPS.

Run with one BLAS thread per package. TeNPy builds gates inside the timed
region and fuses adjacent half steps. MagicQ also records stepwise energies.
Exclude model construction, initial states and accuracy checks for both.
"""

from __future__ import annotations

import argparse
import csv
import sys
from time import perf_counter

import numpy as np
import tenpy
from tenpy.algorithms.tebd import TEBDEngine
from tenpy.models.spins import SpinChain
from tenpy.networks.mps import MPS

import magicq as mq
from magicq.workflows import from_tenpy


def benchmark(n, args, conserve, writer):
    model = SpinChain(dict(L=n, S=0.5, Jx=1.0, Jy=1.0, Jz=1.0, bc_MPS="finite", conserve=conserve))
    peer_initial = MPS.from_product_state(
        model.lat.mps_sites(),
        ["up", "down"] * (n // 2),
        bc="finite",
        dtype=complex,
        unit_cell_width=n,
    )
    initial = mq.MPS.product("01" * (n // 2))
    trunc = mq.Truncation(args.bond, args.cutoff)
    segment = list(range(n // 2 - 2, n // 2 + 2))
    for rep in range(args.repeat + 1):
        peer = peer_initial.copy()
        opts = dict(
            order=2,
            trunc_params=dict(chi_max=args.bond, svd_min=1e-14, trunc_cut=np.sqrt(args.cutoff)),
        )
        for method in ("peer", "mq") if rep % 2 else ("mq", "peer"):
            start = perf_counter()
            if method == "mq":
                evolved = mq.tebd_xxz(initial, args.dt, args.steps, truncation=trunc)
                mq_sec = perf_counter() - start
            else:
                engine = TEBDEngine(peer, model, opts)
                engine.run_evolution(args.steps, args.dt)
                peer_sec = perf_counter() - start
        start = perf_counter()
        imported = from_tenpy(peer)
        import_sec = perf_counter() - start
        rho = peer.get_rho_segment(segment).to_ndarray()
        for i, site in enumerate(segment * 2):
            labels = peer.sites[site].state_labels
            rho = np.take(rho, [labels["up"], labels["down"]], axis=i)
        rho = rho.reshape(16, 16, order="F")
        as_imported = imported.reduced(segment).elements()
        ours = evolved.state.reduced(segment).elements()
        error = np.max(abs(rho - as_imported))
        if error > 1e-9 or not np.isfinite(error):
            raise ValueError(f"Imported reduced state error: {error}")
        if rep:
            writer.writerow(
                [
                    n,
                    args.steps,
                    args.dt,
                    args.bond,
                    args.cutoff,
                    conserve or "none",
                    rep,
                    mq_sec,
                    peer_sec,
                    import_sec,
                    evolved.largest_bond,
                    max(peer.chi),
                    error,
                    np.max(abs(rho - ours)),
                    abs(mq.moments(as_imported).witness2 - mq.moments(ours).witness2),
                ]
            )
            sys.stdout.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sites", type=int, nargs="+", default=[40, 128])
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--dt", type=float, default=0.04)
    parser.add_argument("--bond", type=int, default=32)
    parser.add_argument("--cutoff", type=float, default=1e-12)
    args = parser.parse_args()
    print(
        "MagicQ",
        mq.__version__,
        "TeNPy",
        tenpy.__version__,
        "NumPy",
        np.__version__,
        file=sys.stderr,
    )
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        [
            "sites",
            "steps",
            "dt",
            "cap",
            "cutoff",
            "tenpy_charge",
            "rep",
            "magicq_s",
            "tenpy_s",
            "import_s",
            "magicq_peak_bond",
            "tenpy_final_bond",
            "max_import_error",
            "max_tebd_error",
            "witness_difference",
        ]
    )
    for n in args.sites:
        if n % 2 or n < 4:
            parser.error("use even chain lengths of at least four sites")
        for conserve in (None, "Sz"):
            benchmark(n, args, conserve, writer)


if __name__ == "__main__":
    main()
