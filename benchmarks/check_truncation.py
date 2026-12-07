"""Check truncated block densities under Aer optimization and explicit full-circuit evolution.

This independent control has no timed cells. Every simulator uses the same gate file
and the same cap. The dense, complete statevector provides the common reference.
"""

import argparse
import csv
import io
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from qiskit_aer import AerSimulator
from mps_aer import load_circuit
from run_mps import exact_block, fixture


def native(executable, gates, length, work, cap):
    matrix = work / "native.bin"
    run = subprocess.run(
        [executable, gates, str(length), "1", matrix, str(cap), "0"],
        check=True,
        text=True,
        capture_output=True,
    )
    row = next(csv.DictReader(io.StringIO(run.stdout)))
    return np.fromfile(matrix, dtype=np.complex128).reshape(2**length, 2**length), int(row["peak_bond"])


def aer(gates, length, cap, all_sites):
    circuit = load_circuit(gates)
    circuit.save_density_matrix(list(range(length)), label="rho")
    options = {}
    if all_sites:
        # Save every local tensor to require the whole state as output. Also turn off
        # optional circuit optimizations for an independent comparison of gate order.
        circuit.save_matrix_product_state(label="full_mps")
        options.update(fusion_enable=False, enable_truncation=False)
    sim = AerSimulator(
        method="matrix_product_state",
        precision="double",
        mps_omp_threads=1,
        max_parallel_threads=1,
        matrix_product_state_max_bond_dimension=cap,
        matrix_product_state_truncation_threshold=0.0,
        **options,
    )
    result = sim.run(circuit, shots=1, seed_simulator=6704).result()
    if not result.success:
        raise ValueError("Aer calculation failed")
    data = result.data(0)
    bond = max(map(len, data["full_mps"][1])) if all_sites else ""
    return np.asarray(data["rho"]), bond


def literal_block(path, length, cap):
    """Full-vector reference with a Schmidt truncation after each CNOT in file order."""
    lines = path.read_text().splitlines()
    n, _ = map(int, lines[0].split())
    state = np.zeros(1 << n, dtype=np.complex128)
    state[0] = 1
    discarded_sum = 0.0
    for line in lines[1:]:
        gate, site, value = line.split()
        site = int(site)
        stride = 1 << site
        if gate in ("rx", "rz"):
            half = float(value) / 2
            if gate == "rx":
                c, s = np.cos(half), -1j * np.sin(half)
                rotation = np.array([[c, s], [s, c]])
            else:
                rotation = np.diag(np.exp([-1j * half, 1j * half]))
            state = np.einsum("ab,hbl->hal", rotation, state.reshape(-1, 2, stride)).ravel()
            continue
        if gate != "cx" or int(value) != site + 1:
            raise ValueError("expected nearest-neighbour CNOT with the control to the left")
        pairs = state.reshape(-1, 2, 2, stride)
        pairs[:, :, 1, :] = pairs[:, ::-1, 1, :].copy()
        cut = state.reshape(-1, 2 * stride)
        if min(cut.shape) <= cap:
            continue
        u, singular, vh = np.linalg.svd(cut, full_matrices=False)
        discarded = float(singular[cap:] @ singular[cap:])
        discarded_sum += discarded
        if discarded > 1e-26:
            retained = singular[:cap] / np.linalg.norm(singular[:cap])
            state = ((u[:, :cap] * retained) @ vh[:cap]).ravel()
    cut = state.reshape(-1, 1 << length)
    return cut.T @ cut.conj(), discarded_sum


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = []
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        for n, depth in [(16, 14), (18, 20)]:
            block = 4
            path, sha = fixture(work, n, depth)
            exact = exact_block(path, block)
            literal, discarded_sum = literal_block(path, block, 64)
            for name, cap, all_sites in [
                ("magicq", 64, True),
                ("magicq", 0, True),
                ("aer", 64, False),
                ("aer", 64, True),
                ("aer", None, True),
            ]:
                if name == "magicq":
                    rho, bond = native(args.executable.resolve(), path, block, work, cap)
                else:
                    rho, bond = aer(path, block, cap, all_sites)
                err = np.linalg.norm(rho - exact)
                vs_literal = np.linalg.norm(rho - literal)
                if not np.isfinite(err) or abs(np.trace(rho) - 1) > 5e-9 or (not cap and err > 1e-8):
                    raise ValueError(f"failed exact or physical control for {name}, {n}, {cap}")
                if name == "magicq" and cap == 64 and vs_literal > 5e-10:
                    raise ValueError(f"cap-64 MPS disagrees with the literal dense Schmidt replay at N={n}")
                rows.append(
                    dict(
                        n=n,
                        depth=depth,
                        block=block,
                        input_sha256=sha,
                        simulator=name,
                        cap=cap or 0,
                        all_sites=all_sites,
                        reported_bond=bond,
                        frobenius_vs_exact=err,
                        frobenius_vs_literal_cap64=vs_literal,
                        literal_cap64_discarded_sum=discarded_sum,
                        purity=np.vdot(rho, rho).real,
                    )
                )
    with args.output.open("w", newline="") as stream:
        table = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        table.writeheader()
        table.writerows(rows)


if __name__ == "__main__":
    main()
