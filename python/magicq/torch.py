"""Differentiable Pauli moments on PyTorch CPU, CUDA, ROCm and Metal tensors."""

from __future__ import annotations

import os
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache
from importlib import import_module
from typing import Any

import numpy as np


@dataclass(frozen=True)
class TensorMoments:
    """Real tensors on the input device. The last histogram index is Pauli weight."""

    purity: Any
    fourth_moment: Any
    sre2: Any
    witness2: Any
    weight_second: Any
    weight_fourth: Any


def _torch() -> Any:
    try:
        return import_module("torch")
    except ImportError as exc:
        raise ImportError("Install the PyTorch build for your hardware or magicq[torch].") from exc


def _check(t: Any, a: Any, mixed: bool) -> None:
    with t.no_grad():
        r = a.real
        i = a.imag if a.is_complex() else t.zeros_like(r)
        tol = 2e-5 if r.dtype == t.float32 else 1e-10
        if not mixed:
            if not bool((((r.square() + i.square()).sum(-1) - 1).abs() < tol).all()):
                raise ValueError("Expected finite unit vectors.")
            return
        valid = ((r - r.mT).abs().amax() < tol) & ((i + i.mT).abs().amax() < tol)
        valid &= (r.diagonal(dim1=-2, dim2=-1).sum(-1) - 1).abs().amax() < tol
        valid &= i.diagonal(dim1=-2, dim2=-1).sum(-1).abs().amax() < tol
        if not bool(valid):
            raise ValueError("Expected finite Hermitian density matrices with unit trace.")
        if a.device.type == "mps":
            # Real representation has the same spectrum (each eigenvalue occurs twice).
            a = t.cat((t.cat((r, -i), -1), t.cat((i, r), -1)), -2)
        # The MPS eigensolver may silently run large problems on the CPU.
        # A small diagonal shift accepts semidefinite, rank-deficient densities.
        shifted = a + tol * t.eye(a.shape[-1], device=a.device, dtype=a.dtype)
        if not bool((t.linalg.cholesky_ex(shifted).info == 0).all()):
            raise ValueError("Density must be positive semidefinite.")


def _make_walsh(device: Any, dtype: Any, bits: int) -> Any:
    # Small real Walsh factors convert several butterfly stages into a single GEMM.
    h: Any = np.ones((1, 1), dtype=np.int8)
    for _ in range(bits):
        h = np.block([[h, h], [h, -h]])
    t = _torch()
    with t.inference_mode(False):
        return t.as_tensor(h, device=device, dtype=dtype)


_walsh = lru_cache(maxsize=96)(_make_walsh)


def _transform(v: Any, n: int, factors: dict[int, Any]) -> Any:
    shape = v.shape
    remaining = n
    while remaining:
        bits = min(remaining, 5)
        # Rotate each processed group to the front. After n bits the axes are restored.
        v = (v.reshape(-1, 1 << (n - bits), 1 << bits) @ factors[bits]).transpose(1, 2).contiguous()
        remaining -= bits
    return v.reshape(shape)


def _device(t: Any, a: Any) -> None:
    if not isinstance(a, t.Tensor) or a.dtype not in (
        t.complex64,
        t.complex128,
        t.float32,
        t.float64,
    ):
        raise TypeError("Expected a float32, float64, complex64 or complex128 PyTorch tensor.")
    if a.device.type not in ("cuda", "cpu", "mps") or a.layout != t.strided:
        raise TypeError("Expected a strided CPU, CUDA, ROCm or Metal tensor.")
    if a.device.type == "mps" and os.getenv("PYTORCH_ENABLE_MPS_FALLBACK", "0") != "0":
        raise RuntimeError("Disable PYTORCH_ENABLE_MPS_FALLBACK before launching Python.")


def _compute(a: Any, kind: str | None, validate: bool, rows: int | None, hist: bool) -> Any:
    t = _torch()
    _device(t, a)
    single = kind is None
    if single:
        kind = "state" if a.ndim == 1 else "density"
        a = a[None]
    mixed = kind == "density"
    if (
        kind not in ("state", "density")
        or a.ndim != 2 + mixed
        or not a.numel()
        or (mixed and a.shape[-2] != a.shape[-1])
    ):
        raise ValueError(
            "Use (d,) or (d,d), or set kind='state' for (B,d) or 'density' for (B,d,d)."
        )
    d = a.shape[-1]
    n = d.bit_length() - 1
    if d < 2 or d != 1 << n:
        raise ValueError("The dimension must be a power of two, at least 2.")
    if rows is None:
        rows = max(1, (1 << 22) // (d * a.shape[0]))
    if type(rows) is not int or rows < 1:
        raise ValueError("rows must be a positive integer.")
    with t.autocast(a.device.type, enabled=False):
        if validate:
            _check(t, a, mixed)
        y = t.arange(d, device=a.device)
        if hist:
            weights = t.zeros_like(y)
            for bit in range(n):
                weights += (y >> bit) & 1
        r = a.real.contiguous()
        i = a.imag.contiguous() if a.is_complex() else t.zeros_like(r)
        if mixed:
            # Project also in the backward pass so density gradients are Hermitian.
            r = ((r + r.mT + i - i.mT) * 0.5).flatten(1)

        # Constants constructed inside torch.func can carry a transform level.
        # Reuse them within this call only. If the PyTorch probe is unavailable,
        # keep tensor lifetimes local as well.
        probe = getattr(t._C, "_are_functorch_transforms_active", None)
        transformed = probe is None or probe()
        build = _make_walsh if transformed else _walsh
        factors = {bits: build(a.device, r.dtype, bits) for bits in {min(5, n), n % 5} if bits}

        def tile(x: Any, re: Any, im: Any) -> Any:
            idx = x[:, None] ^ y
            # Hermiticity implies each complex Walsh coefficient is either real or
            # imaginary. Transform Re+Im once, since both even powers ignore the sign.
            if mixed:
                diagonal = re[:, idx + d * y]
            else:
                diagonal = re[:, None, :] * (re - im)[:, idx] + im[:, None, :] * (re + im)[:, idx]
            sq = _transform(diagonal, n, factors).square()
            if not hist:
                return sq.square().sum(dim=(-2, -1))
            # Bound the length of each scatter reduction. A single float32
            # histogram loses low-weight contributions at large d.
            group = min(d, 512)
            bins = weights[x[:, None] | y].reshape(1, -1, group).expand(re.shape[0], -1, -1)
            values = sq.reshape(bins.shape)
            zeros = sq.new_zeros((*bins.shape[:-1], n + 1))
            return t.stack(
                (
                    zeros.scatter_add(2, bins, values).sum(1),
                    zeros.scatter_add(2, bins, values.square()).sum(1),
                )
            )

        # Recompute tile intermediates during backward for a bounded active tile.
        checkpoint = None
        # torch.func does not support the saved tensor hooks used by checkpoint.
        if not transformed and rows < d and a.requires_grad and t.is_grad_enabled():
            checkpoint = import_module("torch.utils.checkpoint").checkpoint
        total = None
        for start in range(0, d, rows):
            x = y[start : start + rows]
            piece = (
                tile(x, r, i)
                if checkpoint is None
                else checkpoint(tile, x, r, i, use_reentrant=False, preserve_rng_state=False)
            )
            total = piece if total is None else total + piece
        result = total / d
        if not hist:
            return result[0] if single else result
        second, fourth = result[:, 0] if single else result
        p, f = second.sum(-1), fourth.sum(-1)
        entropy = p.log2() - f.log2()
        return TensorMoments(p, f, entropy, entropy + 2 * p.log2(), second, fourth)


def moments(
    array: Any, *, kind: str | None = None, validate: bool = True, rows: int | None = None
) -> TensorMoments:
    """Evaluate a vector or density. Set kind='state' or 'density' for batches.

    Validation synchronizes and checks density positivity. Use validate=False
    only for trusted physical states. Set rows to bound the number of XOR
    diagonals per tile. Ordinary autograd replays tiles during backward.
    torch.func transforms retain tile intermediates for differentiation.
    """
    result = _compute(array, kind, validate, rows, True)
    assert isinstance(result, TensorMoments)
    return result


def fourth_moment(
    array: Any, *, kind: str | None = None, validate: bool = True, rows: int | None = None
) -> Any:
    """Compute the normalized Pauli fourth moment without weight binning."""
    return _compute(array, kind, validate, rows, False)


def sre2(vector: Any, *, validate: bool = True, rows: int | None = None) -> Any:
    """Return the pure-state stabilizer Rényi entropy of order two in bits."""
    if getattr(vector, "ndim", 0) != 1:
        raise ValueError("sre2 requires one pure vector.")
    return -fourth_moment(vector, validate=validate, rows=rows).log2()


def witness2(rho: Any, *, validate: bool = True, rows: int | None = None) -> Any:
    """Order-two mixed-state witness in bits. Positive values certify magic."""
    if getattr(rho, "ndim", 0) != 2:
        raise ValueError("witness2 requires one density matrix.")
    f = fourth_moment(rho, validate=validate, rows=rows)
    p = rho.real.square().sum()
    if rho.is_complex():
        p = p + rho.imag.square().sum()
    return 3 * p.log2() - f.log2()


def _register(t: Any, state: Any, validate: bool) -> int:
    _device(t, state)
    if (
        state.ndim not in (1, 2)
        or state.shape[-1] != state.shape[0]
        or state.shape[0] < 2
        or state.shape[0] & (state.shape[0] - 1)
    ):
        raise ValueError("Expected one vector or square density with power-of-two dimension.")
    if validate:
        _check(t, state[None], state.ndim == 2)
    return int(state.shape[0]).bit_length() - 1


def apply_gate(state: Any, gate: Any, sites: int | Iterable[int], *, validate: bool = True) -> Any:
    """Apply a differentiable local unitary. Site zero and sites[0] are low bits."""
    return evolve(state, [(gate, sites)], validate=validate)


def evolve(
    state: Any,
    operations: Iterable[tuple[Any, int | Iterable[int]]],
    *,
    repetitions: int = 1,
    validate: bool = True,
) -> Any:
    """Repeat ordered (unitary, sites) pairs on one dense vector or density.

    The input is left unchanged. Gates and state share a device and dtype.
    The first site is the low bit in each local gate.
    """
    t = _torch()
    n = _register(t, state, validate)
    if type(repetitions) is not int or repetitions < 0:
        raise ValueError("repetitions must be a nonnegative integer.")
    with t.autocast(state.device.type, enabled=False):
        plan = []
        for gate, sites in operations:
            _device(t, gate)
            loc = (sites,) if isinstance(sites, int) else tuple(sites)
            if (
                not loc
                or any(type(q) is not int or not 0 <= q < n for q in loc)
                or len(set(loc)) != len(loc)
            ):
                raise ValueError("Gate sites must be distinct qubits inside the register.")
            d = 1 << len(loc)
            if gate.shape != (d, d):
                raise ValueError("Gate shape must match the number of sites.")
            if gate.device != state.device or gate.dtype != state.dtype:
                raise TypeError("Gate must match the state dtype and device.")
            if validate:
                with t.no_grad():
                    eye = t.eye(d, device=gate.device, dtype=gate.dtype)
                    tol = 2e-5 if gate.real.dtype == t.float32 else 1e-10
                    if not bool((gate.mH @ gate - eye).abs().amax() < tol):
                        raise ValueError("Expected a unitary gate.")
            dst = tuple(range(len(loc)))
            for side in range(state.ndim):
                src = tuple((1 + side) * n - 1 - q for q in reversed(loc))
                plan.append((gate.conj() if side else gate, src, dst))
        shape = (2,) * (n * state.ndim)
        a = state.reshape(shape)
        for _ in range(repetitions):
            for op, axes, front in plan:
                columns = a.movedim(axes, front).reshape(op.shape[0], -1)
                a = (op @ columns).reshape(shape).movedim(front, axes)
        return a.reshape(state.shape)


def depolarize(rho: Any, site: int, probability: Any, *, validate: bool = True) -> Any:
    """Replace one qubit by the maximally mixed state with probability p.

    Supply a real scalar tensor on the same device to differentiate in p.
    """
    t = _torch()
    n = _register(t, rho, validate)
    if rho.ndim != 2 or type(site) is not int or not 0 <= site < n:
        raise ValueError("Expected a density matrix and a valid site.")
    if isinstance(probability, (int, float)):
        probability = rho.real.new_tensor(probability)
    if (
        not isinstance(probability, t.Tensor)
        or probability.ndim != 0
        or probability.device != rho.device
        or probability.dtype != rho.real.dtype
    ):
        raise TypeError("Use a scalar with the same real dtype and device.")
    if validate and not bool((probability >= 0) & (probability <= 1)):
        raise ValueError("probability must lie in [0,1].")
    axes = (n - 1 - site, 2 * n - 1 - site)
    blocks = rho.reshape((2,) * (2 * n)).movedim(axes, (0, 1))
    traced = (blocks[0, 0] + blocks[1, 1]) * 0.5
    ident = t.eye(2, device=rho.device, dtype=rho.real.dtype)
    mixed = ident.reshape(2, 2, *([1] * (2 * n - 2))) * traced
    out = (1 - probability) * blocks + probability * mixed
    return out.movedim((0, 1), axes).reshape(rho.shape)
