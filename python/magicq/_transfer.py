"""Transfer a qubit Pauli-string MPO through a site using two compact products."""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np


class _Run(NamedTuple):
    first: int
    stop: int
    source: int
    swap: bool
    negate: bool
    factor: complex | float


class Transfer(NamedTuple):
    dtype: np.dtype[Any]
    channels: int
    runs: tuple[_Run, ...]


def compile_transfer(host_weights: np.ndarray[Any, Any]) -> Transfer | None:
    """Group adjacent, exactly equal local Pauli factors in projected MPO order.

    Every output must have exactly one incoming channel. Arbitrary factors
    multiplying I, X, Y or Z are allowed. Mixed channels use the dense path.
    """
    if host_weights.ndim != 2 or not host_weights.size or host_weights.shape[0] % 4:
        return None
    if not np.isfinite(host_weights).all():
        return None
    channels = host_weights.shape[1]
    runs: list[_Run] = []
    for k, block in enumerate(host_weights.reshape(-1, 4, channels)):
        incoming = np.flatnonzero(np.any(block != 0, axis=0))
        if len(incoming) != 1:
            return None
        source = int(incoming[0])
        a, b, c, d = block[:, source].tolist()
        if b == c == 0 and a != 0 and (d == a or d == -a):
            op = (False, d != a, a)
        elif a == d == 0 and b != 0 and (c == b or c == -b):
            op = (True, c != b, b)
        else:
            return None
        if runs and runs[-1][3:] == op and source == runs[-1].source + k - runs[-1].first:
            runs[-1] = runs[-1]._replace(stop=k + 1)
        else:
            runs.append(_Run(k, k + 1, source, *op))
    return Transfer(host_weights.dtype, channels, tuple(runs))


def advance(xp: Any, plan: Transfer, env: Any, site: Any, left: bool) -> Any:
    """Compute B†(E ⊗ P)B without forming any Kronecker products.

    With B[i, s, j] ordered from incoming to outgoing, first multiply
    E by the horizontally packed two row blocks of P B. Its output can
    be viewed directly as a stack of (2d, e) matrices for the final B†.
    A run of identities reuses the same B and one vertically stacked E.
    """
    dtype = np.result_type(plan.dtype, env.dtype, site.dtype)
    block = xp.ascontiguousarray(site if left else site.transpose(2, 1, 0), dtype=dtype)
    d, _, e = block.shape
    if env.shape != (plan.channels, d, d):
        raise ValueError("MPO channels or incoming site dimensions disagree.")
    adjoint = block.reshape(2 * d, e).conj().T
    output = xp.empty((plan.runs[-1].stop, e, e), dtype=dtype)
    # Bound the intermediate to 64 MiB or a single channel, whichever is larger.
    batch = max(1, (64 << 20) // (2 * d * e * dtype.itemsize))
    for first, stop, source, swap, negate, factor in plan.runs:
        rhs = block
        if swap or negate or factor != 1:
            rhs = (block[:, ::-1] if swap else block).copy(order="C")
            if negate:
                rhs[:, 1] *= -1
            if factor != 1:
                rhs *= factor
        packed = rhs.reshape(d, 2 * e)
        for start in range(first, stop, batch):
            count = min(batch, stop - start)
            offset = source + start - first
            matrices = env[offset : offset + count].reshape(count * d, d)
            tmp = matrices @ packed
            if count == 1:
                xp.matmul(adjoint, tmp.reshape(2 * d, e), out=output[start])
            else:
                xp.matmul(adjoint, tmp.reshape(count, 2 * d, e), out=output[start : start + count])
            del tmp
    return output
