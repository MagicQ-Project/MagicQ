"""Precision-matched GPU DMRG for the open spin-1/2 XXZ chain at delta=0.75.

Generate independent reference densities on CPU, then run both GPU solvers
against the same file. Never include the reference solve in GPU timings.
"""

import argparse
import hashlib
import json
import os
import platform
import statistics
import time
from pathlib import Path

DELTA = 0.75
ENERGY = 1e-7
TRACE = 1e-4


def bond_energy(np, rho):
    """Sum the bond coherences and the ZZ term, with S = Pauli/2."""
    z = rho.diagonal(axis1=1, axis2=2).real @ np.array([1, -1, -1, 1])
    return float(np.sum(rho[:, 1, 2].real + DELTA * z / 4))


def difference(np, a, b):
    energies = abs(bond_energy(np, a) - bond_energy(np, b)) / (len(a) + 1)
    distance = float(np.abs(np.linalg.eigvalsh(a - b)).sum(axis=1).max() / 2)
    return energies, distance


def solve_reference(np, n, cap, reverse=False):
    import tenpy
    from tenpy.algorithms import dmrg
    from tenpy.models.spins import SpinChain
    from tenpy.networks.mps import MPS

    model = SpinChain(dict(L=n, S=0.5, Jx=1.0, Jy=1.0, Jz=DELTA, conserve="Sz", bc_MPS="finite"))
    basis = model.lat.mps_sites()
    labels = ["up", "down"] if reverse else ["down", "up"]
    state = MPS.from_product_state(basis, labels * (n // 2), dtype="float64", unit_cell_width=n)
    result = dmrg.run(
        state,
        model,
        dict(
            active_sites=2,
            mixer=False,
            min_sweeps=7,
            max_sweeps=11,
            max_E_err=1e-11,
            max_S_err=1e-8,
            trunc_params=dict(chi_max=cap, svd_min=1e-13, trunc_cut=None),
            lanczos_params=dict(N_max=48, P_tol=1e-13, E_tol=1e-13) if n > 8 else {},
            P_tol_to_trunc=None,
        ),
    )
    # Explicit spin labels remove any dependence on charge sorting.
    order = [basis[0].state_index(name) for name in ("down", "up")]
    rho = []
    for j in range(n - 1):
        block = state.get_rho_segment([j, j + 1]).transpose(["p0", "p1", "p0*", "p1*"]).to_ndarray()
        rho.append(block[np.ix_(order, order, order, order)].reshape(4, 4))
    rho = np.asarray(rho)
    np.testing.assert_allclose(rho.imag, 0, atol=1e-12, rtol=0)
    rho = rho.real
    e = bond_energy(np, rho)
    expectation = float(model.H_MPO.expectation_value(state).real)
    np.testing.assert_allclose(e, expectation, atol=1e-9, rtol=0)
    metadata = dict(
        tenpy=tenpy.__version__,
        sites=n,
        delta=DELTA,
        cap=cap,
        actual=max(state.chi),
        initial=labels,
        sweeps=int(result["sweep_statistics"]["sweep"][-1]),
        energy=e,
        mpo_energy=expectation,
        last_shift=float(result["sweep_statistics"]["Delta_E"][-1]),
        norm_error=float(np.linalg.norm(state.norm_test())),
    )
    return metadata, rho


def dense_check(np, rho):
    """Validate the reference generator on an independent eight-site bit Hamiltonian."""
    n = 8
    h = np.zeros((2**n, 2**n))
    for ket in range(2**n):
        for i in range(n - 1):
            opposite = (ket >> i) & 3 in (1, 2)
            h[ket, ket] += (-1 if opposite else 1) * DELTA / 4
            if opposite:
                h[ket ^ (3 << i), ket] += 0.5
    e, v = np.linalg.eigh(h)
    exact = []
    for j in range(n - 1):
        cols = np.moveaxis(v[:, 0].reshape([2] * n), (j, j + 1), (0, 1)).reshape(4, -1)
        exact.append(cols @ cols.T)
    np.testing.assert_allclose(e[0], bond_energy(np, rho), atol=1e-12, rtol=0)
    np.testing.assert_allclose(exact, rho, atol=1e-12, rtol=0)
    return float(np.max(np.abs(rho - exact)))


def validate(np, ref):
    lo, hi = ref["runs"]
    if lo["initial"] != ["down", "up"] or hi["initial"] != ["up", "down"]:
        raise ValueError("Reference runs need opposite starts")
    if not (lo["sites"] == hi["sites"] == 96 and lo["cap"] == 96 and hi["cap"] == 160):
        raise ValueError("Inconsistent reference controls")
    arrays = []
    for r in (lo, hi):
        if not (
            r["delta"] == DELTA
            and r["actual"] == r["cap"]
            and r["sweeps"] >= 7
            and abs(r["last_shift"]) < 1e-9
            and 0 <= r["norm_error"] < 1e-8
        ):
            raise ValueError("Reference has not stabilized")
        rho = np.array(r["rho"])
        if rho.shape != (95, 4, 4) or not np.isfinite(rho).all():
            raise ValueError("Expected all adjacent spin pairs")
        np.testing.assert_allclose(rho, rho.transpose(0, 2, 1), atol=1e-10, rtol=0)
        np.testing.assert_allclose(rho.trace(axis1=1, axis2=2), 1, atol=1e-10, rtol=0)
        if np.linalg.eigvalsh(rho).min() < -1e-10:
            raise ValueError("Invalid pair state")
        np.testing.assert_allclose(
            [r["energy"], r["mpo_energy"]], bond_energy(np, rho), atol=1e-9, rtol=0
        )
        arrays.append(rho)
    err, trace = difference(np, *arrays)
    if err > ENERGY / 10 or trace > TRACE / 10:
        raise ArithmeticError("Reference drift exceeds one tenth of the trial tolerance")
    ed_err = dense_check(np, np.array(ref["small"]))
    return arrays[1], dict(
        reference_energy_drift=err, reference_trace_drift=trace, ed_max_abs=ed_err
    )


def reference(np, path):
    _, small = solve_reference(np, 8, 32)
    runs = []
    for cap, reverse in ((96, False), (160, True)):
        meta, rho = solve_reference(np, 96, cap, reverse)
        runs.append(dict(meta, rho=rho.tolist()))
    obj = dict(runs=runs, small=small.tolist())
    _, evidence = validate(np, obj)
    path.write_text(json.dumps(obj, allow_nan=False) + "\n")
    print(evidence)


def run(np, args, ref, target, evidence):
    import magicq as mq
    from magicq import gpu_sweeps
    import quimb
    import quimb.tensor as qtn
    import accuracy_chain as chain
    from chain_gpu_peer import methods

    n = args.sites = 96
    args.dmrg_dtype = "float64"
    bits = "01" * (n // 2)
    h = mq.OperatorMPO.xxz(n, DELTA)
    x = mq.MPS.product(bits)
    qh = qtn.MPO_ham_heis(n, j=(1.0, 1.0, DELTA), cyclic=False).astype(args.dmrg_dtype)
    qx = qtn.MPS_computational_state(bits, dtype=args.dmrg_dtype)
    np.testing.assert_allclose(
        [h.expectation(x), qx.H @ qh.apply(qx)], -(n - 1) * DELTA / 4, rtol=0, atol=1e-10
    )
    info = dict(
        cutoff=1e-12, tolerance=1e-10, krylov=32, dtype=args.dmrg_dtype, quimb=quimb.__version__
    )
    solvers = methods(qtn, gpu_sweeps, args, info, qh, qx, h, x)
    cap, count = args.bond, args.sweeps
    chain.emit(
        sites=n,
        task="dmrg",
        delta=DELTA,
        reference="TeNPy Sz DMRG",
        reference_sha256=hashlib.sha256(ref).hexdigest(),
        **evidence,
        numpy=np.__version__,
        magicq=mq.__version__,
        machine=platform.machine(),
        backend=args.backend,
        gpu_peer=True,
        native=False,
        dmrg_dtype=args.dmrg_dtype,
        repeat=args.repeat,
        energy=ENERGY,
        local=TRACE,
        dmrg=[[cap, count]],
    )
    chain.emit(task="dmrg", **info)
    ok = True
    times = {name: [] for name in solvers}
    for rep in range(args.repeat + 1):
        for name in list(solvers)[:: -1 if rep % 2 else 1]:
            start = time.perf_counter()
            tensors, iterations, audit = solvers[name](cap, count)
            seconds = time.perf_counter() - start
            bond = max(t.shape[-1] for t in tensors)
            if len(tensors) != n or bond > cap:
                raise ArithmeticError("Invalid MPS length or cap")
            rho = chain.pairs(np, tensors)
            np.testing.assert_allclose(rho.imag, 0, atol=1e-12, rtol=0)
            energy_error, distance = difference(np, rho.real, target)
            passed = energy_error <= ENERGY and distance <= TRACE
            ok &= passed
            chain.emit(
                task="dmrg",
                solver=name,
                cap=cap,
                count=count,
                rep=rep,
                seconds=seconds,
                bond=bond,
                actual_count=iterations,
                trace_distance=distance,
                energy_error_per_site=energy_error,
                passed=passed,
                rho=rho.real.tolist(),
                **audit,
            )
            if rep:
                times[name].append(seconds)
    result = {
        name: dict(
            cap=cap,
            count=count,
            median_seconds=statistics.median(t),
            search_seconds=statistics.median(t),
            min_seconds=min(t),
            max_seconds=max(t),
        )
        for name, t in times.items()
    }
    chain.emit(task="dmrg", matched=ok, results=result)
    if not ok:
        raise SystemExit("XXZ accuracy target missed")


def check(np, ref, target, evidence, log):
    from accuracy_chain_report import summarize

    header, _, *trials, _ = [json.loads(line) for line in log.read_text().splitlines()]
    if (
        header["reference_sha256"] != hashlib.sha256(ref).hexdigest()
        or header["sites"] != 96
        or header["delta"] != DELTA
        or header["energy"] != ENERGY
        or header["local"] != TRACE
        or header["gpu_peer"] is not True
        or header["dmrg_dtype"] != "float64"
    ):
        raise ValueError("Different reference or controls")
    for key, expected in evidence.items():
        np.testing.assert_allclose(header[key], expected, rtol=1e-7, atol=1e-13)
    for row in trials:
        rho = np.array(row["rho"])
        if rho.shape != target.shape or not np.isfinite(rho).all():
            raise ValueError("Missing or invalid trial spin pairs")
        np.testing.assert_allclose(rho, rho.transpose(0, 2, 1), atol=1e-9, rtol=0)
        np.testing.assert_allclose(rho.trace(axis1=1, axis2=2), 1, atol=1e-7, rtol=0)
        np.testing.assert_allclose(
            [row["energy_error_per_site"], row["trace_distance"]],
            difference(np, rho, target),
            atol=1e-13,
            rtol=1e-7,
        )
    print(*list(summarize(log)), sep="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("reference", "run", "check"):
        p = commands.add_parser(command)
        p.add_argument("reference", type=Path)
        if command == "run":
            p.add_argument("--backend", choices=("cuda", "rocm"), default="cuda")
            p.add_argument("--bond", type=int, default=64)
            p.add_argument("--sweeps", type=int, default=6)
            p.add_argument("--repeat", type=int, default=3)
        elif command == "check":
            p.add_argument("log", type=Path)
    args = parser.parse_args()
    for key in (
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "MKL_NUM_THREADS",
        "OMP_NUM_THREADS",
        "NUMBA_NUM_THREADS",
        "QUIMB_NUM_THREAD_WORKERS",
    ):
        os.environ[key] = "2"
    import numpy as np

    if args.command == "reference":
        return reference(np, args.reference)
    ref = args.reference.read_bytes()
    target, evidence = validate(np, json.loads(ref))
    if args.command == "check":
        return check(np, ref, target, evidence, args.log)
    if min(args.repeat, args.sweeps, args.bond) < 1 or args.bond >= 96:
        parser.error("Use positive counts and a bond cap below the reference caps")
    run(np, args, ref, target, evidence)


if __name__ == "__main__":
    main()
