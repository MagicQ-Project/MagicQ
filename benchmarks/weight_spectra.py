"""Benchmark both Pauli-weight spectra. Print CSV to stdout and metadata to stderr.

Use --native-only under v0.2.0 to time its original, smaller output on the same
states. See WEIGHT_SPECTRA.md for controls, inputs and interpretation.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import platform
import sys
import time
from functools import partial
from statistics import median

import numpy as np

import magicq as mq


def histogram(coeff, weights, d):
    # All coefficients are real for Hermitian inputs.
    squares = np.square(coeff.real.reshape(-1))
    second = np.bincount(weights, squares, minlength=d.bit_length()) / d
    np.square(squares, out=squares)
    fourth = np.bincount(weights, squares, minlength=d.bit_length()) / d
    return second, fourth


def tpd(a, weights):
    """NumPy tensorized Pauli decomposition, Hantzko et al., arXiv:2310.13421."""
    data = np.outer(a, a.conj()) if a.ndim == 1 else a
    d = len(a)
    side = d
    while side > 1:
        h = side // 2
        old = data.reshape(-1, 2, h, 2, h)
        data = np.empty((len(old), 4, h, h), dtype=data.dtype)
        aa, b, c, dd = (
            old[:, 0, :, 0, :],
            old[:, 0, :, 1, :],
            old[:, 1, :, 0, :],
            old[:, 1, :, 1, :],
        )
        np.add(aa, dd, out=data[:, 0])
        np.add(b, c, out=data[:, 1])
        np.subtract(b, c, out=data[:, 2])
        data[:, 2] *= 1j
        np.subtract(aa, dd, out=data[:, 3])
        side = h
        del aa, b, c, dd, old
    return histogram(data, weights, d)


def qiskit_spectra(a, operator, sparse):
    data = np.outer(a, a.conj()) if a.ndim == 1 else a
    pauli = sparse.from_operator(operator(data), atol=0, rtol=0)
    weights = np.count_nonzero(pauli.paulis.x | pauli.paulis.z, axis=1)
    return histogram(pauli.coeffs * len(a), weights, len(a))


def native(state):
    m = mq.moments(state, threads=1)
    if hasattr(mq.Moments, "weight_second"):
        return m.weight_second, m.weight_fourth
    return [m.purity], m.weight_fourth


def methods_for(state, array, n, native_only):
    methods = {"magicq": partial(native, state)}
    if not native_only:
        weights = np.zeros(1, dtype=np.intp)
        for _ in range(n):
            weights = (weights[:, None] + [0, 1, 1, 1]).reshape(-1)
        methods["numpy"] = partial(tpd, array, weights)
        if n <= 10:
            from qiskit.quantum_info import Operator, SparsePauliOp

            methods["qiskit"] = partial(qiskit_spectra, array, Operator, SparsePauliOp)
    return methods


def trial(fn, repeat):
    start = time.perf_counter()
    for _ in range(repeat):
        result = fn()
    return (
        (time.perf_counter() - start) / repeat,
        np.asarray(result[0]),
        np.asarray(result[1]),
    )


def compare(writer, n, kind, state, array, args):
    methods = methods_for(state, array, n, args.native_only)
    signature = hashlib.sha256(array.tobytes()).hexdigest()[:16]
    repeats = {}
    _, u_ref, f_ref = trial(methods["magicq"], 1)
    rng = np.random.default_rng(20261216 + n)
    for name, fn in methods.items():
        elapsed, second, fourth = trial(fn, 1)
        np.testing.assert_allclose(second, u_ref, rtol=2e-10, atol=1e-13)
        np.testing.assert_allclose(fourth, f_ref, rtol=2e-10, atol=1e-13)
        repeats[name] = max(1, min(500, round(0.02 / elapsed)))
    times = {name: [] for name in methods}
    for i in range(args.rounds):
        for name in rng.permutation(list(methods)):
            elapsed, second, fourth = trial(methods[name], repeats[name])
            np.testing.assert_allclose(second, u_ref, rtol=2e-10, atol=1e-13)
            np.testing.assert_allclose(fourth, f_ref, rtol=2e-10, atol=1e-13)
            writer.writerow(
                (
                    mq.__version__,
                    n,
                    kind,
                    signature,
                    name,
                    i,
                    repeats[name],
                    elapsed,
                    second.sum(),
                    fourth.sum(),
                    np.max(abs(second - u_ref)),
                    np.max(abs(fourth - f_ref)),
                )
            )
            times[name].append(elapsed)
    print(
        n,
        kind,
        {k: round(median(v) * 1e3, 3) for k, v in times.items()},
        file=sys.stderr,
    )
    sys.stdout.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-only", action="store_true")
    parser.add_argument("--rounds", type=int, default=10)
    args = parser.parse_args()
    for key in (
        "OPENBLAS_NUM_THREADS",
        "RAYON_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OMP_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        if os.environ.get(key) != "1":
            parser.error(f"set {key}=1")
    print(
        platform.platform(),
        sys.version,
        "magicq",
        mq.__version__,
        "numpy",
        np.__version__,
        file=sys.stderr,
    )
    if not args.native_only:
        import qiskit

        print("qiskit", qiskit.__version__, file=sys.stderr)
        if not hasattr(mq.Moments, "weight_second"):
            parser.error("This version only supports --native-only")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        (
            "magicq",
            "n",
            "kind",
            "input_hash",
            "backend",
            "round",
            "repeat",
            "seconds",
            "purity",
            "fourth",
            "max_abs_second",
            "max_abs_fourth",
        )
    )
    rng = np.random.default_rng(20261216)
    for n in (8, 10, 11, 12):
        d = 2**n
        a = rng.normal(size=d) + 1j * rng.normal(size=d)
        b = rng.normal(size=d) + 1j * rng.normal(size=d)
        a /= np.linalg.norm(a)
        b /= np.linalg.norm(b)
        pure = mq.State(a)
        compare(writer, n, "pure", pure, a, args)
        state = mq.Density.mixture([0.7, 0.3], [pure, mq.State(b)])
        compare(writer, n, "mixed", state, state.elements(), args)
        del state


if __name__ == "__main__":
    main()
