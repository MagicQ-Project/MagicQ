"""CPU scans of all subsystem moments under terminal, site-dependent depolarization.

    python benchmarks/regions_scan.py --sizes 9 10 11 12 --profiles 5 100 --seeds 9340

Compare one support sweep plus repeated weighted subset transforms against
constructing each noisy matrix explicitly and recomputing all moments. This
is an end-of-circuit noise benchmark, not an interleaved channel model. The
timed calls include Python result construction. Validation and random input
generation are outside timing. No state is modified between the two paths.
"""

from __future__ import annotations

import argparse
import csv
import sys
from time import perf_counter

import numpy as np

from magicq import _core as mq


def mixture(n, seed):
    rng = np.random.default_rng(seed)
    states = []
    for _ in range(2):
        a = rng.normal(size=1 << n) + 1j * rng.normal(size=1 << n)
        states.append(mq.State(a / np.linalg.norm(a)))
    return mq.Density.mixture([0.5, 0.5], states)


def profiles(n, count):
    # One list per setting. Adjacent qubits always see distinct rates.
    return [
        [float(p * (1 + (q % 4)) / 4) for q in range(n)] for p in np.linspace(0.01, 0.65, count)
    ]


def values(result):
    return np.array([(m.purity, m.fourth_moment, m.sre2, m.witness2) for m in result])


def evaluate(rho, probabilities, threads, cached):
    start = perf_counter()
    table = mq.support_moments(rho, threads) if cached else None
    initial = perf_counter() - start if cached else 0.0
    total = initial
    observations = []
    for rates in probabilities:
        start = perf_counter()
        if cached:
            result = table.moments(rates)
        else:
            noisy = rho.copy()
            for site, rate in enumerate(rates):
                noisy.depolarize(site, rate)
            result = mq.subsystem_moments(noisy, threads)
            del noisy
        total += perf_counter() - start
        observations.append(values(result))
        del result
    return initial, total, np.stack(observations)


def measure(n, seed, counts, threads):
    rho = mixture(n, seed)
    for cached in (True, False):
        evaluate(rho, profiles(n, 1), threads, cached)
    for j, count in enumerate(counts):
        rates = profiles(n, count)
        first = (n + seed + j) % 2 == 0
        results = {flag: evaluate(rho, rates, threads, flag) for flag in (first, not first)}
        initial, reused, a = results[True]
        _, recomputed, b = results[False]
        err = np.max(np.abs(a - b))
        if a.shape != (count, 1 << n, 4) or not np.isfinite(err) or err > 1e-10:
            raise RuntimeError(f"invalid all-mask scan for n={n}, seed={seed}, error={err}")
        yield {
            "version": mq.__version__,
            "kind": "rank2",
            "n": n,
            "seed": seed,
            "profiles": count,
            "threads": threads,
            "first": "cached" if first else "explicit",
            "setup_s": initial,
            "cached_s": reused,
            "explicit_s": recomputed,
            "max_abs_error": err,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=int, nargs="+", default=[9, 10, 11, 12])
    parser.add_argument("--seeds", type=int, nargs="+", default=[9340])
    parser.add_argument("--profiles", type=int, nargs="+", default=[5, 100])
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    if any(not 1 <= n <= 12 for n in args.sizes):
        parser.error("use 1 to 12 qubits for this explicit density-matrix benchmark")
    if min(args.profiles) < 1 or max(args.profiles) > 1000 or args.threads < 1:
        parser.error("use 1 to 1000 profiles and a positive worker count")
    writer = None
    for seed in args.seeds:
        for n in args.sizes:
            for row in measure(n, seed, args.profiles, args.threads):
                if writer is None:
                    writer = csv.DictWriter(sys.stdout, fieldnames=list(row), lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
                sys.stdout.flush()


if __name__ == "__main__":
    main()
