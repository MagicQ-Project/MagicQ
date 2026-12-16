"""Reverse-mode differentiation of directional CTMRG on periodic complex iPEPS."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache
from importlib import import_module
from math import prod
from operator import index
from typing import Any

import numpy as np

from .gpu_ctm import _Absorption, _Layer, _Ring, _basis, _workspace
from .torch import _torch


@dataclass(frozen=True)
class CtmResult:
    """Local densities in the graph and detached diagnostics for a fixed sweep count."""

    rows: int
    cols: int
    densities: tuple[Any, ...]
    iterations: int
    residual: float
    largest_bond: int
    min_relative_gap: float
    hermiticity_error: float
    min_eigenvalue: float

    def density(self, row: int, col: int) -> Any:
        """Return a normalized site density, preserving device and autograd history."""
        row, col = index(row), index(col)
        if not (0 <= row < self.rows and 0 <= col < self.cols):
            raise IndexError("CTM site outside cell")
        return self.densities[row * self.cols + col]


def _prepare(t: Any, tensors: list[Any]) -> tuple[list[_Layer], list[_Ring]]:
    cache: dict[tuple[int, int], Any] = {}
    layers, sites = [], []
    for a in tensors:
        # Internally the four virtual legs go clockwise from up.
        psi = a.to(t.complex128).permute(0, 3, 2, 1, 4)
        dims = tuple(psi.shape[:-1])
        flat = psi.reshape(-1, psi.shape[-1]) / t.linalg.vector_norm(psi)
        w = (flat @ flat.mH).reshape(dims + dims).permute(0, 4, 1, 5, 2, 6, 3, 7)
        w = w.reshape(tuple(d * d for d in dims))
        bases = []
        for i, d in enumerate(dims):
            key = (d, 1 if i < 2 else -1)
            if key not in cache:
                cache[key] = t.as_tensor(_basis(np, *key), device=a.device)
            bases.append(cache[key])
            w = (w.movedim(i, -1) @ cache[key].T).movedim(-1, i)
        layers.append(_Layer(flat, bases, dims, w.real.contiguous()))
        sites.append(
            _Ring(
                [w.real.new_ones((1, 1)) for _ in dims],
                [t.eye(d, device=a.device, dtype=t.float64).reshape(-1, 1, 1) for d in dims],
            )
        )
    return layers, sites


def _factor_vjp(u: Any, s: Any, v: Any, gx: Any, gy: Any) -> Any:
    """Pull back X=U_r S_r^(-1/2), Y=V_r S_r^(-1/2) modulo a common rotation.

    Only the two retained factors enter the environment, on opposite sides
    of the same bond. Their simultaneous right rotation cancels. In this
    gauge the internal block has denominators involving sums, even for
    repeated singular values. See docs/TORCH_CTM.md for the differential.
    """
    r = gx.shape[-1]
    uk, vk = u[..., :r], v[..., :r]
    a, b = u.mT @ gx, v.mT @ gy
    ak, bk = a[..., :r, :], b[..., :r, :]
    sj = s[..., None, :r]
    si = sj.mT
    h = sj.sqrt()
    symmetric = -(ak + bk) / (2 * h * h.mT * (h + h.mT))
    skew = (ak - bk) / (2 * h * (si + sj))
    core = symmetric + symmetric.mT + skew - skew.mT
    left = uk @ core
    right = None
    if s.shape[-1] > r:
        # Differentiate the retained subspace against every discarded mode.
        # Pairs of discarded modes never occur. A split multiplet is rejected.
        q = s[..., r:, None]
        ax, bx = a[..., r:, :], b[..., r:, :]
        denom = h * (sj - q) * (sj + q)
        left = left + u[..., r:] @ ((sj * ax + q * bx) / denom)
        right = v[..., r:] @ ((q * ax + sj * bx) / denom)
    # The thin SVD omits an orthogonal complement on a rectangular cut.
    if u.shape[-2] > s.shape[-1]:
        left = left + (gx - u @ a) / (h * sj)
    if v.shape[-2] > s.shape[-1]:
        extra = (gy - v @ b) / (h * sj)
        right = extra if right is None else right + extra
    out = left @ vk.mT
    return out if right is None else out + uk @ right.mT


@lru_cache(maxsize=1)
def _factor_op() -> Any:
    # Keep PyTorch an optional dependency of the package.
    t = _torch()

    class _Balanced(t.autograd.Function):  # type: ignore[name-defined, misc]
        @staticmethod
        def forward(ctx: Any, m: Any, u: Any, s: Any, v: Any, rank: int) -> tuple[Any, Any]:
            ctx.save_for_backward(u, s, v)
            inv = s[..., None, :rank].rsqrt()
            return u[..., :rank] * inv, v[..., :rank] * inv

        @staticmethod
        def backward(ctx: Any, gx: Any, gy: Any) -> tuple[Any, ...]:
            if t.is_grad_enabled():
                raise RuntimeError("CTMRG supports first derivatives only.")
            u, s, v = ctx.saved_tensors
            return _factor_vjp(u, s, v, gx, gy), None, None, None, None

    return _Balanced.apply


def _right(a: _Absorption, right: Any) -> Any:
    # Match the fused contractions used in gpu_ctm._right. Keep the larger
    # intermediate out of the autograd tape by absorbing the projector first.
    o, p, incoming, lateral = a.center.shape
    _, b, edge = a.w.shape
    c = right.shape[-1]
    z = a.w.reshape(incoming * b, edge) @ right.transpose(0, 1).reshape(edge, lateral * c)
    y = z.reshape(incoming, b, lateral, c).transpose(1, 2).reshape(incoming * lateral, b * c)
    return (a.center.reshape(o * p, incoming * lateral) @ y).reshape(o, p * b, c)


def _left(a: _Absorption) -> Any:
    o, p, incoming, lateral = a.center.shape
    _, r, b = a.before.shape
    edge = a.w.shape[-1]
    z = a.before.reshape(p * r, b) @ a.w.transpose(0, 1).reshape(b, incoming * edge)
    y = z.reshape(p, r, incoming, edge).transpose(1, 2).reshape(p * incoming, r * edge)
    x = a.center.permute(0, 3, 1, 2).reshape(o * lateral, p * incoming) @ y
    return x.reshape(o, lateral, r, edge).transpose(1, 2).reshape(o * r, lateral * edge)


def _cuts(
    t: Any, pairs: list[tuple[Any, Any]], chi: int, rtol: float
) -> tuple[dict[int, tuple[Any, Any]], list[Any]]:
    # Batch equal shapes, including cells with different physical dimensions.
    groups: dict[tuple[Any, ...], list[int]] = {}
    for i, (a, b) in enumerate(pairs):
        groups.setdefault((a.shape, b.shape), []).append(i)
    cuts = {}
    gaps = []
    for ids in groups.values():
        left = t.stack([pairs[i][0] for i in ids])
        right = t.stack([pairs[i][1] for i in ids])
        matrix = left @ right
        scale = t.linalg.vector_norm(matrix, dim=(-2, -1), keepdim=True)
        matrix = matrix / scale.clamp_min(t.finfo(t.float64).tiny)
        with t.no_grad():
            u, s, vh = t.linalg.svd(matrix, full_matrices=False)
            sizes = (s[:, :chi] > rtol * s[:, :1]).sum(-1).tolist()
            if min(sizes) == 0:
                raise ValueError("Singular CTM cut.")
        for rank in set(sizes):
            which = [i for i, size in enumerate(sizes) if size == rank]
            idx = slice(None) if len(which) == len(ids) else which
            if rank < s.shape[1]:
                gaps.append((1 - s[idx, rank] / s[idx, rank - 1]).min())
            # The custom backward is the full analytic derivative through
            # the SVD. Only the numerical rank decision is piecewise constant.
            x, y = _factor_op()(matrix[idx], u[idx], s[idx], vh[idx].mT, rank)
            factor = scale[idx].rsqrt()
            p, q = (right[idx] @ y) * factor, (x.mT @ left[idx]) * factor
            for j, i in enumerate(which):
                cuts[ids[i]] = (p[j], q[j])
    return cuts, gaps


def _move(
    t: Any,
    sites: list[_Ring],
    layers: list[_Layer],
    neighbors: list[tuple[int, ...]],
    k: int,
    chi: int,
    rtol: float,
) -> list[Any]:
    prev, nxt, opp = (k - 1) % 4, (k + 1) % 4, (k + 2) % 4
    expanded = [
        _Absorption(
            site.edges[prev] @ site.corners[k],
            site.corners[nxt] @ site.edges[nxt],
            site.edges[k],
            layer.double.permute(opp, prev, k, nxt),
        )
        for site, layer in zip(sites, layers)
    ]
    pairs = []
    for i, a in enumerate(expanded):
        other = expanded[neighbors[i][nxt]]
        x = _right(other, other.after)
        pairs.append((_left(a), x.transpose(0, 1).reshape(x.shape[1], -1)))
    cuts, gaps = _cuts(t, pairs, chi, rtol)
    for i, a in enumerate(expanded):
        dst = sites[neighbors[i][opp]]
        pl, ql = cuts[neighbors[i][prev]]
        pr, qr = cuts[i]
        x = a.before.transpose(0, 1).reshape(a.before.shape[1], -1) @ pl
        y = qr @ a.after.reshape(-1, a.after.shape[-1])
        z = ql @ _right(a, pr.reshape(a.after.shape[0], a.w.shape[-1], -1))
        dst.corners[k] = x / t.linalg.vector_norm(x)
        dst.corners[nxt] = y / t.linalg.vector_norm(y)
        dst.edges[k] = z / t.linalg.vector_norm(z)
    return gaps


def _density(t: Any, site: _Ring, layer: _Layer) -> Any:
    exposed = [
        (basis.T @ e.reshape(e.shape[0], -1).to(basis.dtype)).reshape(e.shape)
        for basis, e in zip(layer.bases, site.edges)
    ]

    def half(k: int) -> Any:
        h = (
            site.corners[k].to(layer.flat.dtype)
            @ exposed[k]
            @ site.corners[k + 1].to(layer.flat.dtype)
        )
        e = exposed[k + 1]
        a, x, y = h.shape
        b, _, z = e.shape
        m = h.reshape(a * x, y) @ e.transpose(0, 1).reshape(y, b * z)
        return m.reshape(a, x, b, z).transpose(1, 2)

    top, bottom = half(0), half(2)
    metric = (
        top.reshape(-1, prod(top.shape[-2:])) @ bottom.mT.reshape(-1, prod(bottom.shape[-2:])).T
    )
    dims = tuple(d for d in layer.dims for _ in range(2))
    size = prod(layer.dims)
    metric = metric.reshape(dims).permute(0, 2, 4, 6, 1, 3, 5, 7).reshape(size, size)
    rho = layer.flat.T @ (metric @ layer.flat.conj())
    return rho / t.trace(rho)


def _spectra(t: Any, sites: list[_Ring], chi: int) -> Any:
    corners = [c for site in sites for c in site.corners]
    # Diagnostics only. Padding before SVD would add cubic work on early sweeps.
    if all(c.shape == corners[0].shape for c in corners):
        return t.nn.functional.pad(
            t.linalg.svdvals(t.stack(corners)), (0, chi - min(corners[0].shape))
        )
    return t.stack(
        [t.nn.functional.pad(t.linalg.svdvals(c), (0, chi - min(c.shape))) for c in corners]
    )


def ctmrg(
    tensors: Iterable[Any],
    rows: int = 1,
    cols: int = 1,
    chi: int = 16,
    iterations: int = 4,
    *,
    checkpoint: bool = False,
    svd_rtol: float = 1e-8,
    workspace_bytes: int = 1 << 30,
) -> CtmResult:
    """Run fixed CTMRG sweeps and differentiate all local densities.

    Supply a row-major sequence of float64 or complex128 PyTorch site tensors
    (up, left, down, right, physical) on CPU or CUDA-compatible hardware.
    With checkpoint=True, recompute each sweep during reverse mode. The
    workspace guard estimates forward buffers only, excluding saved gradients.
    Each cut retains at most chi singular values above svd_rtol times the
    leading value. Retaining very small modes can destabilize derivatives.
    Inspect residual and min_relative_gap before using a gradient. The derivative
    is first-order, with a locally constant rank at each truncation.
    """
    t = _torch()
    tensors = list(tensors)
    rows, cols, chi, iterations = map(index, (rows, cols, chi, iterations))
    if min(rows, cols, chi, iterations, index(workspace_bytes)) < 1 or rows * cols != len(tensors):
        raise ValueError("Supply one tensor per site and positive CTM dimensions.")
    if not 0 < svd_rtol < 1:
        raise ValueError("svd_rtol must lie strictly between zero and one.")
    if not all(isinstance(x, t.Tensor) and x.ndim == 5 and min(x.shape) > 0 for x in tensors):
        raise TypeError("Each CTM tensor must have shape (up, left, down, right, physical).")
    first = tensors[0]
    if first.dtype not in (t.float64, t.complex128) or first.device.type not in ("cpu", "cuda"):
        raise TypeError("Use CPU or CUDA-compatible double precision tensors.")
    neighbors = [
        tuple(
            ((i // cols + y) % rows) * cols + (i % cols + x) % cols
            for y, x in ((-1, 0), (0, 1), (1, 0), (0, -1))
        )
        for i in range(len(tensors))
    ]
    for a, (up, right, _, _) in zip(tensors, neighbors):
        if a.device != first.device or a.dtype != first.dtype or a.layout != t.strided:
            raise TypeError("CTM tensors must have the same dtype and device and a strided layout.")
        if a.shape[0] != tensors[up].shape[2] or a.shape[3] != tensors[right].shape[1]:
            raise ValueError("Adjacent virtual bond dimensions must agree around the cell.")
    # An SVD batch can hold every site of a uniform cell at once.
    if sum(_workspace([a], chi) for a in tensors) > workspace_bytes:
        raise MemoryError("Estimated CTM forward workspace exceeds workspace_bytes.")
    with t.no_grad():
        norms = t.stack([t.linalg.vector_norm(a) for a in tensors])
        if not bool((t.isfinite(norms) & (norms > 0)).all()):
            raise ValueError("Each CTM tensor must have finite nonzero norm.")

    def sweep(rings: list[_Ring], layers: list[_Layer]) -> tuple[list[_Ring], list[Any]]:
        new = [_Ring(list(r.corners), list(r.edges)) for r in rings]
        gaps = []
        for k in (3, 1, 0, 2):
            gaps.extend(_move(t, new, layers, neighbors, k, chi, svd_rtol))
        return new, gaps

    with t.autocast(first.device.type, enabled=False):
        layers, sites = _prepare(t, tensors)
        previous = first.real.new_zeros((4 * len(sites), chi))
        all_gaps = [first.real.new_ones(())]
        use_checkpoint = (
            checkpoint and t.is_grad_enabled() and any(a.requires_grad for a in tensors)
        )
        if use_checkpoint:
            recompute = import_module("torch.utils.checkpoint").checkpoint
        for i in range(iterations):
            if use_checkpoint:
                sites, gaps = recompute(
                    sweep, sites, layers, use_reentrant=False, preserve_rng_state=False
                )
            else:
                sites, gaps = sweep(sites, layers)
            all_gaps.extend(gaps)
            if i == iterations - 2:
                with t.no_grad():
                    previous = _spectra(t, sites, chi)
        rho = tuple(_density(t, site, layer) for site, layer in zip(sites, layers))
        densities = tuple((a + a.mH) * 0.5 for a in rho)
        with t.no_grad():
            delta = t.linalg.vector_norm(_spectra(t, sites, chi) - previous, dim=1).max()
            error = t.stack([t.linalg.vector_norm(a - a.mH) for a in rho]).max()
            if not bool(t.isfinite(error)):
                raise ValueError("Invalid CTM density.")
            minimum = t.stack([t.linalg.eigvalsh(a).min() for a in densities]).min()
            residual, gap, herm, eig = t.stack(
                (delta, t.stack(all_gaps).min(), error, minimum)
            ).tolist()
    if gap <= 1e-10 and any(a.requires_grad for a in densities):
        raise ValueError("CTM cut splits a degenerate subspace. Increase chi.")
    return CtmResult(
        rows,
        cols,
        densities,
        iterations,
        residual,
        max(max(c.shape) for site in sites for c in site.corners),
        gap,
        herm,
        eig,
    )
