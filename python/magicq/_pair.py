"""Factor the spin indices out of large two-site Hamiltonian actions."""

from __future__ import annotations

from functools import lru_cache
from typing import Any, NamedTuple

import numpy as np


class PairPlan(NamedTuple):
    # Runs of L[g] (I x I) R[h] with consecutive environment indices.
    runs: tuple[tuple[int, int, int], ...]
    # All interactions on the same pair of environments share two products.
    terms: tuple[tuple[int, int, np.ndarray[Any, Any]], ...]
    # Unfactorable channels keep both projected matrices.
    dense: tuple[int, ...]


def compile_pair(wl: np.ndarray[Any, Any], wr: np.ndarray[Any, Any]) -> PairPlan | None:
    """Analyze only MPO coefficients. No thresholding or gauge assumptions."""
    groups: dict[tuple[int, int], np.ndarray[Any, Any]] = {}
    a = wl.reshape(-1, 4, wl.shape[1])
    b = wr.reshape(-1, 4, wr.shape[1])
    if len(a) != len(b):
        raise ValueError("Mismatched MPO bond")
    il, ir = a.any(axis=1), b.any(axis=1)
    nl, nr = il.sum(axis=1), ir.sum(axis=1)
    nonzero = (nl > 0) & (nr > 0)
    separable = (nl == 1) & (nr == 1)
    dense = np.flatnonzero(nonzero & ~separable).tolist()
    g = np.flatnonzero(separable)
    idx_l, idx_r = il[g].argmax(1), ir[g].argmax(1)
    # One vectorized Kronecker product per retained channel, in bra/ket order.
    lhs = a[g, :, idx_l].reshape(-1, 2, 2)
    rhs = b[g, :, idx_r].reshape(-1, 2, 2)
    ops = np.einsum("gij,gkl->gikjl", lhs, rhs).reshape(-1, 4, 4)
    for i, j, op in zip(idx_l.tolist(), idx_r.tolist(), ops):
        if (i, j) in groups:
            groups[i, j] += op
        else:
            groups[i, j] = op
    if not groups or len(dense) > len(wl) // 8:
        return None
    eye = np.eye(4)
    runs: list[tuple[int, int, int]] = []
    terms = []
    for (i, j), op in sorted(groups.items()):
        if np.array_equal(op, eye):
            if runs and (i, j) == (runs[-1][0] + runs[-1][2], runs[-1][1] + runs[-1][2]):
                a0, b0, c = runs[-1]
                runs[-1] = a0, b0, c + 1
            else:
                runs.append((i, j, 1))
        elif op.any():
            terms.append((i, j, op))
    if not runs and not terms:
        return None
    return PairPlan(tuple(runs), tuple(terms), tuple(dense))


@lru_cache(maxsize=4)
def _accumulate(xp: Any) -> Any:
    # Contract the four physical amplitudes and add them to the result in
    # one pass. Never read an uninitialized output on the first channel.
    return xp.ElementwiseKernel(
        "raw T src, raw T gate, int64 stride, bool first",
        "T result",
        """
        const long long spin = (i / stride) & 3;
        const long long base = i - spin * stride;
        T value = gate[4 * spin] * src[base];
        #pragma unroll
        for (int j = 1; j < 4; ++j)
            value += gate[4 * spin + j] * src[base + j * stride];
        result = first ? value : result + value;
        """,
        "mq_spin_accumulate",
    )


class PairAction:
    """Apply the virtual factors at half the projected matrix dimension."""

    def __init__(self, xp: Any, plan: PairPlan, left: Any, right: Any, dl: Any, dr: Any) -> None:
        self.xp = xp
        self.d, self.e = d, e = left.shape[1], right.shape[1]
        self.dense = dl, dr
        self.fused = xp is not np and not xp.cuda.runtime.is_hip
        self.terms: list[tuple[Any, Any, Any]] = []
        if plan.terms:
            gates = xp.asarray(np.stack([m for _, _, m in plan.terms]))
            self.terms = [(left[i], right[j].T, gates[k]) for k, (i, j, _) in enumerate(plan.terms)]
        # Do not pack or transpose the input tensors. Bound each batch of products.
        width = max(1, (64 << 20) // (4 * d * e * left.dtype.itemsize))
        self.runs: list[tuple[Any, Any, int]] = []
        for i, j, count in plan.runs:
            for off in range(0, count, width):
                k = min(width, count - off)
                lhs = left[i + off : i + off + k].reshape(k * d, d)
                rhs = right[j + off : j + off + k].transpose(0, 2, 1)
                self.runs.append((lhs, rhs, k))

    def __call__(self, v: Any) -> Any:
        d, e = self.d, self.e
        dl, dr = self.dense
        x = v.reshape(d, 4 * e)
        out = None
        if dl is not None:
            out = (
                ((dl @ v.reshape(2 * d, 2 * e)) @ dr.transpose(0, 2, 1))
                .sum(axis=0)
                .reshape(4 * d, e)
            )
        for lhs, rhs, k in self.runs:
            h = (lhs @ x).reshape(k, 4 * d, e)
            part = (h @ rhs).sum(axis=0) if k > 1 else h[0] @ rhs[0]
            if out is None:
                out = part
            else:
                out += part
            del h, part
        for lhs, rhs, m in self.terms:
            # The physical matrix acts on four amplitudes for each bond pair.
            # Right environments are transposed, never complex conjugated.
            if self.fused:
                part = (lhs @ x).reshape(4 * d, e) @ rhs
                first = out is None
                if first:
                    out = self.xp.empty_like(part)
                _accumulate(self.xp)(part, m, np.int64(e), first, out)
                del part
                continue
            w = m @ v.reshape(d, 4, e)
            part = (lhs @ w.reshape(d, 4 * e)).reshape(4 * d, e) @ rhs
            if out is None:
                out = part
            else:
                out += part
            del w, part
        if out is None:
            raise RuntimeError("Empty factorization")
        return out.reshape(-1)
