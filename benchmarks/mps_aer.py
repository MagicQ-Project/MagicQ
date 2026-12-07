"""Qiskit Aer matrix_product_state baseline, using its public native CPU implementation.

See https://qiskit.github.io/qiskit-aer/tutorials/7_matrix_product_state_method.html
Both backends receive the same gate file. The Aer result includes its ordinary
Python job submission, internal circuit assembly and retrieval of the saved block state.
"""
import argparse
import csv
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator


def load_circuit(path):
    lines = path.read_text().splitlines()
    n, layers = map(int, lines[0].split())
    circuit = QuantumCircuit(n)
    for line in lines[1:]:
        op, site, value = line.split()
        if op == "cx":
            circuit.cx(int(site), int(value))
        else:
            getattr(circuit, op)(float(value), int(site))
    return circuit


def run(path, length, repeats, output, cap=None, cutoff=None):
    circuit = load_circuit(path)
    circuit.save_density_matrix(list(range(length)), label="rho")
    sim = AerSimulator(method="matrix_product_state", precision="double", mps_omp_threads=1,
                       max_parallel_threads=1, matrix_product_state_max_bond_dimension=cap if cap is not None else 128,
                       matrix_product_state_truncation_threshold=cutoff if cutoff is not None else 1e-13)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    extra = ["discarded_weight_sum"] if cap is not None else []
    writer.writerow(["repeat","seconds","reduction_seconds","purity","peak_bond",*extra])
    for repeat in range(repeats+1):
        start = perf_counter()
        result = sim.run(circuit, shots=1, seed_simulator=6704).result()
        rho = np.asarray(result.data(0)["rho"], dtype=np.complex128)
        elapsed = perf_counter()-start
        if not result.success or rho.shape != (2**length,2**length):
            raise ValueError("Aer returned an invalid block")
        if not repeat:
            rho.tofile(output)
        else:
            writer.writerow([repeat,elapsed,"",np.vdot(rho,rho).real,"",*([""] if extra else [])])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("fixture", type=Path)
    p.add_argument("block", type=int)
    p.add_argument("repeats", type=int)
    p.add_argument("output", type=Path)
    p.add_argument("cap", type=int, nargs="?")
    p.add_argument("cutoff", type=float, nargs="?")
    args = p.parse_args()
    if (args.cap is None) != (args.cutoff is None):
        p.error("specify both the bond cap and the cutoff")
    run(args.fixture,args.block,args.repeats,args.output,args.cap,args.cutoff)
