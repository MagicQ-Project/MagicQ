"""Pauli moments for regions of a dense state or an open density MPO."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from operator import index
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np

from . import _core


@dataclass(frozen=True)
class IntervalMoments:
    """One row per zero-based half-open interval [start, stop).

    All logs use base two. A positive witness beyond the error tolerance
    certifies magic. Nonpositive values are inconclusive. On very long
    blocks, raw moments can underflow even when witness2 remains finite.

    filtered_witness2 is NaN when either raw moment is below the smallest
    normal float64, or when subtracting the identity leaves at most
    sqrt(float64 epsilon) of either moment (about 1.49e-8). For a small
    dense block, mixed_witnesses sums the nonidentity terms directly.
    """

    start: np.ndarray
    stop: np.ndarray
    purity: np.ndarray
    fourth_moment: np.ndarray
    witness2: np.ndarray
    filtered_witness2: np.ndarray

    def __len__(self) -> int:
        return len(self.start)


@dataclass(frozen=True)
class IntervalProjection:
    """Weight and unnormalized octahedron margin in the uniform-string subspace.

    A positive margin beyond numerical error certifies magic. Small branch
    probabilities can make this test inconclusive. It depends on the basis.
    """

    start: np.ndarray
    stop: np.ndarray
    probability: np.ndarray
    margin: np.ndarray

    def __len__(self) -> int:
        return len(self.start)


def _bounds(
    n: int,
    max_length: int | None,
    start: int,
    stop: int | None,
    limit: int,
) -> tuple[int, int, int]:
    first = index(start)
    last = n if stop is None else index(stop)
    width = n if max_length is None else index(max_length)
    if not 0 <= first <= last <= n or (max_length is not None and not 1 <= width <= n):
        raise ValueError("Require 0 <= start <= stop <= n and 1 <= max_length <= n.")
    if limit <= 0:
        raise ValueError("max_elements must be positive.")
    count = sum(min(n - i, width) for i in range(first, last))
    if count > limit:
        raise ValueError("Too many intervals. Use a shorter max_length or batch start and stop.")
    return width, first, last


def _indices(n: int, width: int, first: int, last: int) -> tuple[np.ndarray, np.ndarray]:
    import numpy as np

    # Allocate these arrays only after the native sweep has freed its row buffer.
    starts = np.arange(first, last, dtype=np.int64)
    counts = np.minimum(n - starts, width)
    left = np.repeat(starts, counts)
    right = np.repeat(starts + counts - counts.cumsum(), counts)
    right += np.arange(1, left.size + 1, dtype=np.int64)
    return left, right


def subsystem_moments(
    state: Any,
    threads: int = 1,
    max_elements: int = 1 << 22,
    *,
    subsets: Sequence[Sequence[int]] | None = None,
) -> list[_core.Moments]:
    """Get moments in mask order, or select a sequence of subsets of sites.

    Without subsets the result includes the empty mask at zero. Bit i refers
    to site i. With subsets, return the selected rows in the requested order.
    A dense support table is still built. Use Density.reduced for a single
    small region of a larger matrix. For a range of terminal noise strengths
    build support_moments once and call its moments method repeatedly.
    """
    import numpy as np

    if subsets is None:
        return _core.subsystem_moments(state, threads, max_elements)
    if isinstance(state, (_core.State, _core.Density)):
        n = state.qubits()
    elif isinstance(state, np.ndarray) and state.ndim in (1, 2):
        n = state.shape[0].bit_length() - 1
    else:
        raise TypeError("Expected a dense State, Density or complex128 array.")
    masks = []
    for subset in subsets:
        mask = 0
        for site in subset:
            i = index(site)
            if not 0 <= i < n or (mask & (1 << i)):
                raise ValueError("Each subset must contain distinct valid qubit indices.")
            mask |= 1 << i
        masks.append(mask)
    table = _core.support_moments(state, threads, max_elements)
    # For sparse queries the balanced reduction avoids producing 2**n Python
    # objects. Switch back to the shared transform before repeated trees cost more.
    work = sum(1 << bin(mask).count("1") for mask in masks)
    if work <= max(1, n) * (1 << n):
        return [table.region(mask) for mask in masks]
    values = table.moments()
    return [values[mask] for mask in masks]


def interval_moments(
    state: Any,
    max_length: int | None = None,
    *,
    start: int = 0,
    stop: int | None = None,
    max_elements: int = 2_000_000,
    threads: int = 1,
) -> IntervalMoments:
    """Compute reduced moments on contiguous intervals using the CPU.

    Pass a State, Density, C-contiguous complex128 array, or MPO. The dense
    path uses a table of 2**n masks. The MPO path sweeps over left endpoints
    in [start, stop) and needs no dense matrix. The stop argument limits
    left endpoints only. A zero stop selects no rows. Empty queries validate
    the input and skip the sweep. The thread count applies to the dense path.
    See IntervalMoments for the precision guard on filtered_witness2.
    """
    import numpy as np

    cap = index(max_elements)
    mpo = isinstance(state, _core.MPO)
    if isinstance(state, (_core.State, _core.Density, _core.MPO)):
        n = state.qubits()
    elif isinstance(state, np.ndarray) and state.ndim in (1, 2):
        n = state.shape[0].bit_length() - 1
    else:
        raise TypeError("Pass a State, Density, complex128 array or MPO.")
    width, a, b = _bounds(n, max_length, start, stop, cap)
    if mpo and threads != 1:
        raise ValueError("MPO interval sweeps currently use a single worker.")
    if a == b:
        if isinstance(state, np.ndarray):
            _core._validate_region_array(state)
        if not 0 <= index(threads) <= np.iinfo(np.uint32).max:
            raise ValueError("threads must be a nonnegative unsigned integer.")
        left, right = np.empty((2, 0), dtype=np.int64)
        return IntervalMoments(left, right, *np.empty((4, 0)))
    if mpo:
        purity, fourth, witness = _core._mpo_interval_moments(state, width, cap, a, b)
        left, right = _indices(n, width, a, b)
    else:
        table = _core.support_moments(state, threads, cap)
        left, right = _indices(n, width, a, b)
        rows = [table.region((1 << int(j)) - (1 << int(i))) for i, j in zip(left, right)]
        del table
        purity = np.fromiter((r.purity for r in rows), float, count=len(rows))
        fourth = np.fromiter((r.fourth_moment for r in rows), float, count=len(rows))
        witness = np.fromiter((r.witness2 for r in rows), float, count=len(rows))
        del rows
    # A subtraction that loses half the mantissa can amplify trace drift
    # into an apparent signal. Subnormal raw moments also lack a reliable
    # relative precision scale. The native log-domain witness stays separate.
    info = np.finfo(float)
    tol = np.sqrt(info.eps)
    with np.errstate(under="ignore"):
        identity = np.exp2(-(right - left).astype(float))
        second = purity - identity
        fourth0 = fourth - identity
        valid = (
            (purity >= info.tiny)
            & (fourth >= info.tiny)
            & (second > tol * purity)
            & (fourth0 > tol * fourth)
        )
    filtered = np.full(len(left), np.nan)
    scale = 1 - identity[valid]
    filtered[valid] = 3 * np.log2(second[valid] / scale) - np.log2(fourth0[valid] / scale)
    return IntervalMoments(left, right, purity, fourth, witness, filtered)


def interval_projection(
    state: _core.MPO,
    max_length: int | None = None,
    *,
    start: int = 0,
    stop: int | None = None,
    max_elements: int = 2_000_000,
) -> IntervalProjection:
    """Test the all-zero/all-one subspace over intervals of an MPO.

    For diagonal entries u, v and coherence z, return u+v and
    2*(abs(Re z)+abs(Im z)-min(u,v)). The interval index conventions
    are identical to interval_moments. A failed test cannot rule out magic.
    """
    if not isinstance(state, _core.MPO):
        raise TypeError("Use MPO.from_density(rho) for a dense density matrix.")
    import numpy as np

    cap = index(max_elements)
    n = state.qubits()
    width, a, b = _bounds(n, max_length, start, stop, cap)
    if a == b:
        probability, margin = np.empty((2, 0))
    else:
        probability, margin = _core._mpo_interval_projection(state, width, cap, a, b)
    left, right = _indices(n, width, a, b)
    return IntervalProjection(left, right, probability, margin)
