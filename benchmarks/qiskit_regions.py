"""All subsets of a mixed state, with equal array outputs and reuse on both paths.

Qiskit provides tensorized Pauli decomposition. The support reduction
and batched local channel queries on that path are a NumPy adapter.
Each invocation handles one size and seed in a fresh process.
"""

import argparse
import csv
import os
import sys
from time import perf_counter

for key in (
    "RAYON_NUM_THREADS",
    "OMP_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "QISKIT_NUM_PROCS",
):
    os.environ[key] = "1"
os.environ["QISKIT_PARALLEL"] = "FALSE"

import magicq as mq
import numpy as np
import qiskit
from qiskit.quantum_info import Operator, SparsePauliOp


def from_qiskit(matrix, profiles):
    d = len(matrix.data)
    n = d.bit_length() - 1
    op = SparsePauliOp.from_operator(matrix, atol=0, rtol=0)
    # Little-endian Pauli supports, including the identity at mask 0.
    packed = np.packbits(op.paulis.x | op.paulis.z, axis=1, bitorder="little")
    masks = packed.view(np.uint8 if n <= 8 else "<u2").reshape(-1)
    powers = np.square(d * op.coeffs.real)
    table = np.stack(
        (
            np.bincount(masks, weights=powers, minlength=d),
            np.bincount(masks, weights=np.square(powers), minlength=d),
        )
    )
    del op, powers, masks, packed
    # Use the same weighted subset transform, vectorized over all profiles.
    values = np.broadcast_to(table, (len(profiles), 2, d)).copy()
    weights = (1 - np.asarray(profiles)) ** 2
    factors = np.stack((weights, weights**2), axis=1)
    for j in range(n):
        rows = values.reshape(len(profiles), 2, -1, 2, 1 << j)
        low, high = rows[:, :, :, 0, :], rows[:, :, :, 1, :]
        high *= factors[:, :, j, None, None]
        high += low
        high *= 0.5
    purity, fourth = values[:, 0], values[:, 1]
    entropy = np.log2(purity / fourth)
    return np.stack((purity, fourth, entropy, entropy + 2 * np.log2(purity)), axis=-1)


def from_magicq(matrix, profiles):
    return mq.support_moments(matrix, threads=1).scan(profiles)


def from_list(matrix, profiles):
    table = mq.support_moments(matrix, threads=1)
    return np.array(
        [
            [(r.purity, r.fourth_moment, r.sre2, r.witness2) for r in table.moments(p)]
            for p in profiles
        ]
    )


def run(n, seed, repeats):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=(2, 1 << n)) + 1j * rng.normal(size=(2, 1 << n))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    rho = mq.Density.mixture([0.5, 0.5], [mq.State(s) for s in v])
    matrix = rho.elements()
    inputs = (rho, Operator(matrix))
    matrix.setflags(write=False)
    for i, count in enumerate((1, 100)):
        rates = [
            [float(p * (1 + q % 4) / 4) for q in range(n)] for p in np.linspace(0.01, 0.65, count)
        ]
        for rep in range(repeats + 1):
            first = (seed + n + rep + i) % 2
            times, results = {}, {}
            for key in (first, 1 - first):
                fn = (from_magicq, from_qiskit)[key]
                start = perf_counter()
                results[key] = fn(inputs[key], rates)
                times[key] = perf_counter() - start
            if any(r.shape != (count, 1 << n, 4) for r in results.values()):
                raise ValueError("unexpected output size")
            err = np.abs(results[0] - results[1]).max()
            if not err <= 1e-10:
                raise ValueError(f"disagreement at {n}, {seed}, {rep}: {err}")
            # Also record the public raw-array path once per seed. It
            # includes the extra positive-semidefinite check on import.
            start = perf_counter()
            original = from_list(rho, rates)
            list_time = perf_counter() - start
            if not np.array_equal(original, results[0]):
                raise ValueError("inconsistent list and array results")
            del original
            raw_time = None
            if rep == repeats and count == 100:
                start = perf_counter()
                raw = from_magicq(matrix, rates)
                raw_time = perf_counter() - start
                if not np.max(np.abs(raw - results[0])) <= 1e-10:
                    raise ValueError("invalid raw density result")
                del raw
            del results
            if rep:
                yield [
                    mq.__version__,
                    qiskit.__version__,
                    np.__version__,
                    n,
                    seed,
                    count,
                    rep,
                    ("magicq", "qiskit")[first],
                    times[0],
                    times[1],
                    err,
                    raw_time,
                    list_time,
                ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("n", type=int, choices=range(1, 13))
    parser.add_argument("seed", type=int)
    parser.add_argument("--repeats", type=int, choices=range(1, 11), default=3)
    args = parser.parse_args()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        "magicq qiskit numpy n seed profiles repeat first magicq_s adapter_s max_abs_error raw_array_s list_s".split()
    )
    writer.writerows(run(args.n, args.seed, args.repeats))
