"""Equal-output interval moments from the same noisy density MPO.

    python benchmarks/quimb_intervals.py --backend numpy --sizes 32 64 128 256
    python benchmarks/quimb_intervals.py --backend cupy --lengths 3 5

The independent adapter uses a quimb MPO and batched Pauli contractions
in NumPy or CuPy. It caches the exterior traces and advances all left
endpoints together. It is designed for short windows, not length scaling.
MagicQ calls its CPU interval kernel. The inputs are resident before timing.
Both paths return host arrays of (purity, fourth moment, SRE2, W2) ordered
by left endpoint and then length. CSV also reports native MagicQ timing
before Python list-to-array conversion. Use quimb_s / magicq_array_s for
equal-output comparisons. This measures the specific adapter below, not
a native quimb magic observable or a GPU implementation of MagicQ.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from time import perf_counter

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"

import numpy as np
import quimb
import quimb.tensor as qtn
from threadpoolctl import threadpool_limits

from magicq import _core as mq


def prepare(n, depth, seed):
    rng = np.random.default_rng(seed)
    state = mq.MPS.product("0" * n)
    circuit = mq.Circuit(n)
    for layer in range(depth):
        for q in range(n):
            y, z = rng.uniform(0.0, 2 * np.pi, 2)
            circuit.ry(q, y).rz(q, z)
        for q in range(layer % 2, n - 1, 2):
            circuit.cnot(q, q + 1)
    # Across each cut, at most ceil(depth/2) CNOTs each double the bond.
    cap = 1 << ((depth + 1) // 2)
    info = state.apply(circuit, mq.Truncation(cap, 0.0))
    if not info.discarded_weight_sum <= 1e-20:
        raise RuntimeError("unexpected truncation")
    rho = mq.MPO.pure(state)
    for q in range(n):
        rho.depolarize(q, 0.03)
    return rho, info.discarded_weight_sum


def quimb_input(rho, xp):
    """Match MagicQ's ket+2*bra layout to quimb's left, right, ket, bra."""
    sites = rho.tensors()
    arrays = []
    for i, a in enumerate(sites):
        ldim, _, rdim = a.shape
        x = a.reshape(ldim, 2, 2, rdim).transpose(0, 3, 2, 1)
        if i == 0:
            x = x[0]
        elif i == len(sites) - 1:
            x = x[:, 0]
        arrays.append(xp.asarray(x, dtype=xp.complex128))
    mpo = qtn.MatrixProductOperator(arrays, shape="lrud")
    bond = mpo.max_bond()
    # Pack open ends and unequal internal bonds for batched matrix products.
    packed = xp.zeros((len(sites), bond, bond, 2, 2), dtype=xp.complex128)
    for i, block in enumerate(mpo.arrays):
        if i == 0:
            block = block[None]
        elif i == len(sites) - 1:
            block = block[:, None]
        packed[i, :block.shape[0], :block.shape[1]] = block
    paulis = xp.asarray(
        [[[1, 0], [0, 1]], [[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]],
        dtype=xp.complex128,
    )
    return qtn.Tensor(packed, inds=("site", "l", "r", "ket", "bra")), qtn.Tensor(
        paulis, inds=("p", "bra", "ket")
    )


def boundaries(trace, xp):
    """Left and right exclusive products of the identity-transfer matrices."""
    n, bond, _ = trace.shape
    left = xp.zeros((n, bond), dtype=xp.complex128)
    right = xp.zeros_like(left)
    left[0, 0] = right[-1, 0] = 1
    if xp is np:
        for i in range(1, n):
            left[i] = left[i-1] @ trace[i-1]
            right[-i-1] = trace[-i] @ right[-i]
    else:
        # Parallel prefix/suffix products amortize GPU launches.
        a, b = trace.copy(), trace.copy()
        stride = 1
        while stride < n - 1:
            a[stride:] = a[:-stride] @ a[stride:]
            b[:-stride] = b[:-stride] @ b[stride:]
            stride *= 2
        left[1:] = a[:-1, 0]
        right[:-1] = b[1:, :, 0]
    return left, right


def quimb_moments(sites, paulis, length, xp):
    # T(l,p,r) = sum_ij rho(l,i,j,r) P(p,j,i).
    transfer = qtn.tensor_contract(
        sites, paulis, output_inds=("site", "l", "p", "r"), optimize="greedy"
    ).data
    n, bond = transfer.shape[:2]
    transfer = xp.ascontiguousarray(transfer)
    left, right = boundaries(transfer[:, :, 0], xp)
    # One final Pauli label and a right boundary are common to all lengths
    # ending at the same site. The other labels stay open until closure.
    ending = (transfer.reshape(n, bond * 4, bond) @ right[:, :, None]).reshape(n, bond, 4)
    step = transfer.reshape(n, bond, 4 * bond)
    env = left[:, None, :]
    out = xp.zeros((n, length, 2), dtype=xp.float64)
    for k in range(length):
        coeff = env @ ending[k:]
        # Hermitian marginals have real Pauli expectations.
        squares = coeff.real**2
        out[:n-k, k, 0] = squares.sum(axis=(1, 2)) / (2**(k+1))
        out[:n-k, k, 1] = (squares**2).sum(axis=(1, 2)) / (2**(k+1))
        if k + 1 < length:
            env = (env[:-1] @ step[k:-1]).reshape(n-k-1, -1, bond)
    # Include output transfer in GPU timing. No device work remains pending.
    if xp is not np:
        out = xp.asnumpy(out)
    rows = out[np.arange(n)[:, None] + np.arange(length) < n]
    p, f = rows.T
    logp = np.log2(p)
    s = logp - np.log2(f)
    return np.column_stack((p, f, s, s + 2 * logp))


def measure(xp, n, depth, length, seed, repeats):
    rho, loss = prepare(n, depth, seed)
    sites, paulis = quimb_input(rho, xp)
    if xp is not np:
        xp.cuda.get_current_stream().synchronize()
    for rep in range(repeats + 1):
        mq_first = (rep + seed) % 2 == 0
        for run_mq in (mq_first, not mq_first):
            if run_mq:
                start = perf_counter()
                items = rho.interval_moments(length)
                native = perf_counter() - start
                a = np.array([(m.purity, m.fourth_moment, m.sre2, m.witness2) for m in items])
                array_s = perf_counter() - start
                del items
            else:
                start = perf_counter()
                b = quimb_moments(sites, paulis, length, xp)
                if xp is not np:
                    xp.cuda.get_current_stream().synchronize()
                peer_s = perf_counter() - start
        expected = length * n - length * (length - 1) // 2
        if a.shape != (expected, 4) or b.shape != a.shape:
            raise RuntimeError("incorrect interval count")
        err = np.max(np.abs(a - b))
        if not np.isfinite(err) or err > 1e-10:
            raise RuntimeError(f"interval disagreement n={n}, seed={seed}, error={err}")
        if rep:
            yield dict(
                magicq=mq.__version__, quimb=quimb.__version__, backend=xp.__name__,
                backend_version=xp.__version__, n=n, depth=depth, bond=sites.shape[1],
                max_length=length, rows=expected, seed=seed, rep=rep, loss=loss,
                first="magicq" if mq_first else "quimb", magicq_s=native,
                magicq_array_s=array_s, quimb_s=peer_s, max_abs_error=err,
            )
        del a, b


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["numpy", "cupy"], default="numpy")
    parser.add_argument("--sizes", nargs="+", type=int, default=[32, 64, 128, 256])
    parser.add_argument("--lengths", nargs="+", type=int, default=[3, 5])
    parser.add_argument("--seeds", nargs="+", type=int, default=[9430, 9431, 9432, 9433, 9434])
    parser.add_argument("--depth", type=int, choices=[1, 2, 3, 4], default=2)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if min(args.sizes) < 2 or max(args.sizes) > 65536 or args.repeats < 1:
        parser.error("use 2 to 65536 sites and a positive number of repeats")
    if min(args.lengths) < 1 or max(args.lengths) > min(6, min(args.sizes)):
        parser.error("window length must lie in [1, min(6, n)]")
    # The largest live open-label batch scales as sites * 4**(length-1) * bond.
    # Bound it independently of available host or accelerator memory.
    bond_cap = 4 ** ((args.depth + 1) // 2)
    if max(args.sizes) * 4 ** (max(args.lengths) - 1) * bond_cap > 2**24:
        parser.error("shorten the window or the chain to reduce the Pauli-label workspace")
    if args.backend == "cupy":
        import cupy as xp
    else:
        xp = np
    writer = None
    with threadpool_limits(limits=1):
        for n in args.sizes:
            for seed in args.seeds:
                for length in args.lengths:
                    for row in measure(xp, n, args.depth, length, seed, args.repeats):
                        if writer is None:
                            writer = csv.DictWriter(sys.stdout, fieldnames=list(row), lineterminator="\n")
                            writer.writeheader()
                        writer.writerow(row)
                        sys.stdout.flush()


if __name__ == "__main__":
    main()
