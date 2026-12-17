"""Validate CUDA support masks on random inputs and independent encoded pairs."""

import argparse
import csv
import sys
import time

import cupy as cp
import magicq as mq
import numpy as np

from magicq import gpu


def oracle(n, probabilities):
    masks = np.arange(1 << n)
    purity = np.ones(len(masks))
    fourth = np.ones(len(masks))
    for j in range(n // 2):
        k = j + n // 2
        selected = ((masks >> j) & 1) + ((masks >> k) & 1)
        q = (1 - probabilities[j]) * (1 - probabilities[k])
        purity *= np.where(selected == 2, (1 + 3 * q**2) / 4, 0.5**selected)
        fourth *= np.where(selected == 2, (1 + 2 * q**4) / 4, 0.5**selected)
    entropy = np.log2(purity / fourth)
    return np.stack([purity, fourth, entropy, entropy + 2 * np.log2(purity)])


def invoke(fn):
    cp.cuda.get_current_stream().synchronize()
    t = time.perf_counter()
    result = fn()
    cp.cuda.get_current_stream().synchronize()
    return result, time.perf_counter() - t


def run(n, kind, seed, workers):
    d = 1 << n
    rng = np.random.default_rng(seed)
    if kind == "encoded":
        psi = mq.State.zero(n)
        circuit = mq.Circuit(n)
        for j in range(n // 2):
            circuit.h(j).t(j).cnot(j, j + n // 2)
        circuit.apply(psi)
        vector = psi.amplitudes()
    else:
        vector = rng.normal(size=d) + 1j * rng.normal(size=d)
        vector /= np.linalg.norm(vector)
        if kind == "mixed":
            vector = np.outer(vector, vector.conj()) * 0.79 + np.eye(d) * 0.21 / d
        host = mq.support_moments(vector, threads=workers)
    array = cp.asarray(vector)
    # Inputs are normalized by construction. Exclude cubic PSD checks from this test.
    table, build = invoke(lambda: gpu.support_moments(array, validate=False))
    for k in (0, 1):
        p = k * ((7 * np.arange(n) + 3) % 11) / 32
        result, query = invoke(lambda: table.moments(p))
        cols = ("purity", "fourth_moment", "sre2", "witness2")
        measured = np.stack([getattr(result, name).get() for name in cols])
        if kind == "encoded":
            expected = oracle(n, p)
        else:
            rows = host.moments(p.tolist())
            expected = np.array([[getattr(row, name) for row in rows] for name in cols])
        if measured.shape != (4, d) or expected.shape != (4, d):
            raise RuntimeError("missing mask")
        err = np.max(np.abs(measured - expected))
        if not err <= 1e-10:
            raise RuntimeError(f"{kind} n={n} profile={k} error={err}")
        yield [
            n,
            kind,
            seed if kind != "encoded" else "",
            k,
            d,
            build,
            query,
            err,
            measured[0, -1],
            measured[1, -1],
        ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--large", action="store_true", help="include an expensive 20-qubit run")
    args = parser.parse_args()
    cases = [("mixed", [4, 8, 10]), ("pure", [4, 8, 12, 14, 16]), ("encoded", [10, 16])]
    if args.large:
        cases += [("encoded", [20])]
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        "n kind seed profile masks table_s query_s max_abs_error "
        "global_purity global_fourth".split()
    )
    for kind, sizes in cases:
        for n in sizes:
            count = 1 if kind == "encoded" else 5
            for seed in range(8400, 8400 + count):
                writer.writerows(run(n, kind, seed, 2))
                sys.stdout.flush()


if __name__ == "__main__":
    main()
