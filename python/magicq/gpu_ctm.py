"""Directional corner transfer for periodic iPEPS, with device-resident densities."""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import dataclass, replace
from importlib import import_module
from math import isfinite, prod
from operator import index
from typing import Any

import numpy as np

from ._core import UnitCellIPEPS


@dataclass(frozen=True)
class CtmResult:
    """One solve for the whole cell. Diagnostics are worst cases over all sites."""

    rows: int
    cols: int
    densities: tuple[Any, ...]
    iterations: int
    residual: float
    largest_bond: int
    hermiticity_error: float
    min_eigenvalue: float
    converged: bool
    backend: str
    min_relative_gap: float

    def density(self, row: int, col: int) -> Any:
        """Return the site's Hermitian density array without copying it to the host."""
        row, col = index(row), index(col)
        if not (0 <= row < self.rows and 0 <= col < self.cols):
            raise IndexError("CTM site outside cell")
        return self.densities[row * self.cols + col]


@dataclass
class _Ring:
    corners: list[Any]
    edges: list[Any]


@dataclass
class _Layer:
    flat: Any
    bases: list[Any]
    dims: tuple[int, ...]
    double: Any


def _basis(xp: Any, d: int, sign: int) -> Any:
    """Hermitian basis on the ket-major bond, conjugated on opposite legs."""
    m: Any = np.eye(d * d, dtype=np.complex128)
    for i in range(d):
        for j in range(i + 1, d):
            a, b = i * d + j, j * d + i
            m[a, a] = m[a, b] = 2**-0.5
            m[b, a] = 1j * sign * 2**-0.5
            m[b, b] = -m[b, a]
    return xp.asarray(m)


def _prepare(xp: Any, tensors: list[Any]) -> tuple[list[_Layer], list[_Ring]]:
    layers = []
    rings = []
    cache: dict[tuple[int, int], Any] = {}
    for t in tensors:
        # Sweep clockwise from up. The input uses up, left, down, right.
        psi = xp.asarray(t).transpose(0, 3, 2, 1, 4)
        dims = psi.shape[:-1]
        flat = psi.reshape(-1, psi.shape[-1])
        w = flat @ flat.conj().T
        w = (
            w.reshape(dims + dims)
            .transpose(0, 4, 1, 5, 2, 6, 3, 7)
            .reshape(tuple(d * d for d in dims))
        )
        bases = []
        for k, d in enumerate(dims):
            key = (d, 1 if k < 2 else -1)
            if key not in cache:
                cache[key] = _basis(xp, *key)
            bases.append(cache[key])
            # This is one matrix product per leg, independent of the site volume.
            x = xp.moveaxis(w, k, -1)
            w = xp.moveaxis((x.reshape(-1, d * d) @ cache[key].T).reshape(x.shape), -1, k)
        layers.append(_Layer(flat, bases, dims, xp.ascontiguousarray(w.real)))
        rings.append(
            _Ring([xp.ones((1, 1)) for _ in dims], [xp.eye(d).reshape(d * d, 1, 1) for d in dims])
        )
    return layers, rings


@dataclass
class _Absorption:
    before: Any
    after: Any
    w: Any
    center: Any


def _absorb(site: _Ring, layer: _Layer, k: int) -> _Absorption:
    prev, nxt, opp = (k - 1) % 4, (k + 1) % 4, (k + 2) % 4
    before = site.edges[prev] @ site.corners[k]  # (p,r,b)
    after = site.corners[nxt] @ site.edges[nxt]  # (a,t,c)
    w = site.edges[k]  # (incoming,b,t)
    center = layer.double.transpose(opp, prev, k, nxt)  # (o,p,incoming,a)
    return _Absorption(before, after, w, center)


def _left(s: _Absorption) -> Any:
    """Precontract the first corner into the edge before absorbing the layer."""
    o, p, incoming, a = s.center.shape
    _, r, b = s.before.shape
    t = s.w.shape[-1]
    # Fuse the two batch axes into one GEMM to avoid replicating either factor.
    z = s.before.reshape(p * r, b) @ s.w.transpose(1, 0, 2).reshape(b, incoming * t)
    y = z.reshape(p, r, incoming, t).transpose(0, 2, 1, 3).reshape(p * incoming, r * t)
    x = s.center.transpose(0, 3, 1, 2).reshape(o * a, p * incoming) @ y
    return x.reshape(o, a, r, t).transpose(0, 2, 1, 3).reshape(o * r, a * t)


def _right(s: _Absorption, right: Any) -> Any:
    """Contract the second corner or its projector without forming an enlarged edge."""
    o, p, incoming, a = s.center.shape
    _, b, t = s.w.shape
    c = right.shape[-1]
    z = s.w.reshape(incoming * b, t) @ right.transpose(1, 0, 2).reshape(t, a * c)
    y = z.reshape(incoming, b, a, c).transpose(0, 2, 1, 3).reshape(incoming * a, b * c)
    return (s.center.reshape(o * p, incoming * a) @ y).reshape(o, p * b, c)


def _cut(xp: Any, s: _Absorption, other: _Absorption, chi: int) -> tuple[Any, Any, Any]:
    a = _left(s)
    x = _right(other, other.after)
    b = x.transpose(1, 0, 2).reshape(x.shape[1], -1)
    ab = a @ b
    norm = xp.linalg.norm(ab)
    ab /= xp.maximum(norm, np.finfo(float).tiny)
    u, v, vh = xp.linalg.svd(ab, full_matrices=False)
    rank = int(xp.count_nonzero(v[:chi] > 1e-12 * v[0]))
    if rank == 0:
        raise ValueError("singular CTM cut")
    # Detect a rank cap that splits a multiplet. Such a projection can select
    # different symmetry sectors on different devices even at a fixed point.
    gap = 1 - v[rank] / v[rank - 1] if rank == chi and rank < v.size else None
    # The unscaled singular values enforce Q @ P = I.
    inv = 1 / xp.sqrt(v[:rank] * norm)
    return (b @ vh[:rank].T) * inv[None, :], inv[:, None] * (u[:, :rank].T @ a), gap


def _move(
    xp: Any,
    sites: list[_Ring],
    layers: list[_Layer],
    neighbors: list[tuple[int, ...]],
    k: int,
    chi: int,
    gaps: list[Any],
) -> None:
    prev, nxt, opp = (k - 1) % 4, (k + 1) % 4, (k + 2) % 4
    enlarged = [_absorb(s, layer, k) for s, layer in zip(sites, layers)]
    cuts = [_cut(xp, s, enlarged[neighbors[i][nxt]], chi) for i, s in enumerate(enlarged)]
    for i, s in enumerate(enlarged):
        dst = sites[neighbors[i][opp]]
        pl, ql, _ = cuts[neighbors[i][prev]]
        pr, qr, gap = cuts[i]
        if gap is not None:
            gaps.append(gap)
        before = s.before.transpose(1, 0, 2).reshape(s.before.shape[1], -1)
        after = s.after.reshape(-1, s.after.shape[-1])
        x = before @ pl
        y = qr @ after
        z = ql @ _right(s, pr.reshape(s.after.shape[0], s.w.shape[-1], -1))
        dst.corners[k] = x / xp.linalg.norm(x)
        dst.corners[nxt] = y / xp.linalg.norm(y)
        dst.edges[k] = z / xp.linalg.norm(z)


def _density(xp: Any, s: _Ring, layer: _Layer) -> tuple[Any, Any, Any]:
    # Bilinear ring contraction. The bra is already conjugated in the layer.
    exposed = [
        (m.T @ e.reshape(e.shape[0], -1)).reshape(e.shape) for m, e in zip(layer.bases, s.edges)
    ]

    def half(k: int) -> Any:
        h = s.corners[k] @ exposed[k] @ s.corners[k + 1]
        e = exposed[k + 1]
        a, x, y = h.shape
        b, _, z = e.shape
        m = h.reshape(a * x, y) @ e.transpose(1, 0, 2).reshape(y, b * z)
        return m.reshape(a, x, b, z).transpose(0, 2, 1, 3)

    top, bottom = half(0), half(2)
    metric = (
        top.reshape(-1, prod(top.shape[-2:]))
        @ bottom.swapaxes(-2, -1).reshape(-1, prod(bottom.shape[-2:])).T
    )
    dims = tuple(d for d in layer.dims for _ in range(2))
    size = prod(layer.dims)
    metric = metric.reshape(dims).transpose(0, 2, 4, 6, 1, 3, 5, 7).reshape(size, size)
    rho = layer.flat.T @ (metric @ layer.flat.conj())
    norm = xp.trace(rho)
    if not bool(xp.isfinite(norm) & (xp.abs(norm) > 0)):
        raise ValueError("invalid CTM normalization")
    rho /= norm
    h = (rho + rho.conj().T) * 0.5
    return h, xp.linalg.norm(rho - rho.conj().T), xp.linalg.eigvalsh(h).min()


def _workspace(tensors: list[Any], chi: int) -> int:
    # Estimate live application arrays including complex open rings. Excludes library
    # scratch and caching allocators. One cut at a time keeps SVD storage local.
    base = 0
    peak = 0
    for t in tensors:
        *dims, p = t.shape
        q = max(dims) ** 2
        n = prod(dims)
        base += 8 * (n * n + 24 * chi**2 * q + 8 * q * q + 2 * n * p + 2 * p * p)
        peak = max(peak, 8 * (12 * n * n + 20 * (chi * q) ** 2 + 10 * p * p))
    return base + peak


def ctmrg(
    cell: UnitCellIPEPS,
    chi: int = 16,
    iterations: int = 64,
    tolerance: float = 1e-8,
    *,
    backend: str = "cuda",
    workspace_bytes: int = 1 << 30,
) -> CtmResult:
    """Compute all local densities in one directional CTMRG solve.

    The cell is a periodic complex UnitCellIPEPS. The value chi caps the boundary rank.
    The default requires CuPy on the current GPU. Use backend="numpy" for explicit
    host verification. The workspace guard estimates the size of application arrays
    and excludes vendor library scratch space and memory pools.
    Always inspect convergence and repeat with larger chi to test truncation.
    """
    chi, iterations, workspace_bytes = index(chi), index(iterations), index(workspace_bytes)
    if chi < 1 or iterations < 1 or not isfinite(tolerance) or tolerance < 0 or workspace_bytes < 1:
        raise ValueError("invalid CTM controls")
    if not isinstance(cell, UnitCellIPEPS):
        raise TypeError("expected a UnitCellIPEPS")
    rows, cols = cell.rows(), cell.cols()
    tensors = cell.tensors()
    required = _workspace(tensors, chi)
    if required > workspace_bytes:
        raise MemoryError(f"estimated CTM workspace {required} bytes exceeds {workspace_bytes}")
    xp = _arrays(backend)
    guard: Any = nullcontext()
    if backend != "numpy":
        guard = import_module("cupyx").errstate(linalg="raise")
    with guard:
        return _solve(tensors, rows, cols, chi, iterations, tolerance, backend, xp)


def _solve(
    tensors: list[Any],
    rows: int,
    cols: int,
    chi: int,
    iterations: int,
    tolerance: float,
    backend: str,
    xp: Any,
) -> CtmResult:
    neighbors = [
        tuple(
            ((i // cols + y) % rows) * cols + (i % cols + x) % cols
            for y, x in ((-1, 0), (0, 1), (1, 0), (0, -1))
        )
        for i in range(len(tensors))
    ]
    layers, sites = _prepare(xp, tensors)
    last = xp.zeros((4 * len(sites), chi))
    stable = 0
    target = max(2, rows, cols)
    min_gap = 1.0
    for _sweep in range(1, iterations + 1):
        gaps: list[Any] = []
        for k in (3, 1, 0, 2):
            _move(xp, sites, layers, neighbors, k, chi, gaps)
        corners = [c for site in sites for c in site.corners]
        spectra = xp.zeros_like(last)
        shape = corners[0].shape
        if backend != "rocm" and max(shape) <= 32 and all(c.shape == shape for c in corners):
            # One batched Jacobi solve for the small uniform corners on CUDA.
            stack = xp.stack(corners)
            values = (
                xp.abs(stack[:, 0, :])
                if shape == (1, 1)
                else xp.linalg.svd(stack, compute_uv=False)
            )
            spectra[:, : min(shape)] = values
        else:
            for i, corner in enumerate(corners):
                values = xp.linalg.svd(corner, compute_uv=False)
                spectra[i, : values.size] = values
        delta = xp.linalg.norm(spectra - last, axis=1).max()
        if gaps:
            residual, gap = xp.stack((delta, xp.stack(gaps).min())).tolist()
            if not isfinite(gap):
                raise ValueError("nonfinite CTM projector gap")
            min_gap = min(min_gap, gap)
        else:
            residual = float(delta)
        if not isfinite(residual):
            raise ValueError("nonfinite CTM corner")
        last = spectra
        stable = stable + 1 if residual <= tolerance else 0
        if stable >= target:
            break
    out = [_density(xp, s, layer) for s, layer in zip(sites, layers)]
    error = float(xp.stack([x[1] for x in out]).max())
    minimum = float(xp.stack([x[2] for x in out]).min())
    if not isfinite(error) or not isfinite(minimum):
        raise ValueError("nonfinite CTM density")
    largest = max(max(c.shape) for s in sites for c in s.corners)
    return CtmResult(
        rows,
        cols,
        tuple(x[0] for x in out),
        _sweep,
        residual,
        largest,
        error,
        minimum,
        stable >= target and error < 1e-7 and minimum >= -5e-9 and min_gap > 1e-10,
        backend,
        min_gap,
    )


def _arrays(backend: str) -> Any:
    xp: Any = np
    if backend in ("cuda", "rocm"):
        try:
            xp = import_module("cupy")
        except ImportError as exc:
            raise ImportError("GPU CTMRG requires CuPy built for the requested backend") from exc
        if bool(xp.cuda.runtime.is_hip) != (backend == "rocm"):
            raise RuntimeError(f"CuPy was not built for {backend}")
    elif backend != "numpy":
        raise ValueError("backend must be 'cuda', 'rocm' or 'numpy'")

    return xp


def batch_ctmrg(
    cells: Sequence[UnitCellIPEPS],
    chi: int = 16,
    iterations: int = 64,
    tolerance: float = 1e-8,
    *,
    devices: Sequence[int] | None = None,
    backend: str = "cuda",
    workspace_bytes: int = 1 << 30,
) -> list[CtmResult]:
    """Distribute independent cells across visible GPUs in input order.

    Each worker solves whole cells sequentially within its own workspace budget.
    All returned densities are NumPy arrays. The result's backend identifies the
    compute device family. The NumPy backend executes serially without device IDs.
    """
    batch = tuple(cells)
    if not batch:
        raise ValueError("expected at least one iPEPS cell")
    if not all(isinstance(cell, UnitCellIPEPS) for cell in batch):
        raise TypeError("expected a sequence of UnitCellIPEPS")

    def solve(cell: UnitCellIPEPS) -> CtmResult:
        return ctmrg(
            cell, chi, iterations, tolerance, backend=backend, workspace_bytes=workspace_bytes
        )

    if backend == "numpy":
        if devices is not None:
            raise ValueError("devices require a GPU backend")
        return [solve(cell) for cell in batch]

    from .multi_gpu import _run

    cp = _arrays(backend)

    def worker(lo: int, hi: int) -> list[CtmResult]:
        output = []
        for i in range(lo, hi):
            result = solve(batch[i])
            arrays = tuple(cp.asnumpy(x) for x in result.densities)
            output.append(replace(result, densities=arrays))
            del result
        return output

    return [result for group in _run(cp, devices, len(batch), worker) for result in group]
