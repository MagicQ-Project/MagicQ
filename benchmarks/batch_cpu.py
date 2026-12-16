"""Compare explicit CPU batching to a persistent Python thread pool.

All cases use the same normalized complex128 input and four workers. The largest
case checks the two spectra against purity and the independent scalar reduction.
"""

from __future__ import annotations

import csv
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import magicq as mq


def serial(row):
    return mq.moments(row, threads=1)


def main():
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        ("n", "rows", "backend", "round", "seconds", "max_abs_purity", "max_abs_fourth")
    )
    rng = np.random.default_rng(20261216)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for n, count in (
            (4, 8192),
            (8, 64),
            (10, 16),
            (12, 4),
            (12, 2),
            (14, 4),
            (16, 1),
        ):
            shape = count, 2**n
            a = rng.normal(size=shape) + 1j * rng.normal(size=shape)
            a /= np.linalg.norm(a, axis=1, keepdims=True)
            a.setflags(write=False)
            fourth = np.array([mq.fourth_moment(row, threads=4) for row in a])
            methods = ["batch", "pool"] if count > 1 else ["batch"]
            for i in range(-1, 5):
                for name in rng.permutation(methods):
                    start = time.perf_counter()
                    if name == "batch":
                        result = mq.batch_moments(a, "state", threads=4)
                    else:
                        result = list(pool.map(serial, a))
                    elapsed = time.perf_counter() - start
                    purity = np.array([r.purity for r in result])
                    f = np.array([r.fourth_moment for r in result])
                    np.testing.assert_allclose(purity, 1, rtol=1e-10, atol=0)
                    np.testing.assert_allclose(f, fourth, rtol=1e-10, atol=0)
                    if i >= 0:
                        writer.writerow(
                            (
                                n,
                                count,
                                name,
                                i,
                                elapsed,
                                abs(purity - 1).max(),
                                abs(f - fourth).max(),
                            )
                        )
                    del result
            sys.stdout.flush()


if __name__ == "__main__":
    main()
