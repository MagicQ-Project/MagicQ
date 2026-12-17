"""Optional CUDA measurements on CuPy or CUDA DLPack arrays. No CPU fallback."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np


def _cupy() -> Any:
    try:
        cp = import_module("cupy")
    except ImportError as exc:
        raise ImportError(
            "Install magicq[cuda12] or magicq[cuda13] for your CUDA runtime."
        ) from exc
    if cp.cuda.runtime.is_hip:
        raise RuntimeError("This kernel requires NVIDIA CUDA.")
    return cp


@dataclass(frozen=True)
class DeviceMoments:
    """CuPy results. Batch is the leading axis and weight is the trailing axis."""

    purity: Any
    fourth_moment: Any
    sre2: Any
    witness2: Any
    weight_second: Any
    weight_fourth: Any


@lru_cache(maxsize=128)
def _kernel(
    device: int,
    n: int,
    mixed: bool,
    final: bool,
    length: int,
    stride: int,
    tiles: int,
    threads: int,
    scalar: bool,
    support_stripes: int = 0,
) -> Any:
    cp = _cupy()
    config = dict(
        SCALAR=int(scalar),
        SUPPORT_STRIPES=support_stripes,
        D=1 << n,
        BINS=n + 1,
        MIXED=int(mixed),
        FINAL=int(final),
        LENGTH=length,
        TILE_SIZE=2048,
        STRIDE=stride,
        TILES=tiles,
        THREADS=threads,
    )
    defs = "".join(f"#define {k} {v}\n" for k, v in config.items())
    return cp.RawKernel(defs + Path(__file__).with_name("_paired.cu").read_text(), "paired")


def _input(cp: Any, a: Any) -> Any:
    if not isinstance(a, cp.ndarray):
        if not hasattr(a, "__dlpack_device__") or a.__dlpack_device__()[0] != 2:
            raise TypeError(
                "Expected a CUDA array. Transfer host data explicitly with cupy.asarray."
            )
        a = cp.from_dlpack(a)
    if a.device.id != cp.cuda.Device().id:
        raise ValueError("Use the CUDA device that owns the input array.")
    if a.dtype != cp.complex128 or not a.flags.c_contiguous or a.data.ptr % 16:
        raise TypeError(
            "Expected aligned C-order complex128. Use cupy.ascontiguousarray(x, dtype=cupy.complex128) or copy misaligned data."
        )
    return a


def _check(cp: Any, a: Any, mixed: bool) -> None:
    if not bool(cp.isfinite(a).all()):
        raise ValueError("Non-finite input.")
    if not mixed:
        if not bool((cp.abs(cp.linalg.norm(a, axis=-1) - 1) < 1.0e-10).all()):
            raise ValueError("State norm must be one.")
        return
    for rho in a:
        if abs(complex(cp.trace(rho)) - 1) > 1.0e-10 or not cp.allclose(
            rho, rho.T.conj(), rtol=0, atol=1.0e-12
        ):
            raise ValueError("Density must be Hermitian with unit trace.")
        # A trusted caller may skip this cubic check after state preparation.
        eigen = cp.linalg.eigvalsh(rho)
        if not bool(cp.isfinite(eigen).all()) or float(eigen.min()) < -1.0e-10:
            raise ValueError("Density must be positive semidefinite.")


def moments(
    array: Any, *, kind: str | None = None, validate: bool = True, workspace_bytes: int = 256 << 20
) -> DeviceMoments:
    """Compute exact moments and weight histograms on the current CUDA stream.

    By default accept one vector or square density matrix. For a batch use
    kind='state' with (B,d) or kind='density' with (B,d,d). The caller must
    keep input storage alive and unchanged until stream completion. Validation
    synchronizes. For already verified physical states validate=False avoids it.
    The workspace limit covers scratch and partial histograms, excluding inputs,
    validation, outputs and backend reduction storage. No autograd is recorded.
    """
    result = _compute(array, kind, validate, workspace_bytes, False)
    assert isinstance(result, DeviceMoments)
    return result


def fourth_moment(
    array: Any, *, kind: str | None = None, validate: bool = True, workspace_bytes: int = 256 << 20
) -> Any:
    """Return only the normalized fourth moment on device, avoiding weight binning."""
    return _compute(array, kind, validate, workspace_bytes, True)


def sre2(vector: Any, *, validate: bool = True, workspace_bytes: int = 256 << 20) -> Any:
    """Pure-state stabilizer Rényi entropy of order two, in bits."""
    cp = _cupy()
    v = _input(cp, vector)
    if v.ndim != 1:
        raise ValueError("sre2 requires one pure vector. For mixed inputs use moments().witness2.")
    # A single tile per XOR row needs no second transform, no accumulation
    # loop and no batch bookkeeping. This path also avoids a separate finite
    # check, since the Euclidean norm propagates infinities and NaNs.
    d = v.size
    if 2 <= d <= 4096 and d & (d - 1) == 0 and int(workspace_bytes) >= 8 * d:
        if validate and not abs(float(cp.linalg.norm(v)) - 1) < 1.0e-10:
            raise ValueError("Expected a finite unit vector.")
        threads = max(64, min(256, d // 2))
        first = _kernel(v.device.id, d.bit_length() - 1, False, False, d // 2, 1, 1, threads, True)
        partial = cp.empty(d, cp.float64)
        # The single-tile scalar specialization never accesses scratch.
        first((d,), (threads,), (v, np.uint64(0), partial, np.uint64(0)))
        return -cp.log2(partial.sum() / d)
    return -cp.log2(fourth_moment(v, validate=validate, workspace_bytes=workspace_bytes))


def _compute(
    array: Any,
    kind: str | None,
    validate: bool,
    workspace_bytes: int,
    scalar: bool,
    *,
    row_range: tuple[int, int] | None = None,
) -> Any:
    cp = _cupy()
    a = _input(cp, array)
    single = kind is None
    if single:
        kind = "state" if a.ndim == 1 else "density"
        a = a[None]
    mixed = kind == "density"
    if (
        kind not in ("state", "density")
        or a.ndim != 2 + mixed
        or not a.size
        or (mixed and a.shape[-1] != a.shape[-2])
    ):
        raise ValueError(
            "Use (d,) or (d,d) for a single input. For a batch specify kind='state' (B,d) or kind='density' (B,d,d)."
        )
    d = a.shape[-1]
    n = d.bit_length() - 1
    if d != 1 << n or not 1 <= n <= 22:
        raise ValueError("CUDA exact moments require a power of two from 2 to 2**22.")
    start, stop = row_range if row_range is not None else (0, d)
    if row_range is not None and (not single or not 0 <= start < stop <= d):
        raise ValueError("A row shard must be a nonempty subrange of a single input.")
    if validate:
        _check(cp, a, mixed)
    batch = a.shape[0]
    tile = min(2048, d // 2)
    groups = (d // 2) // tile
    stride = min(256, 2048 // groups)
    parts = tile // stride if groups > 1 else 1
    bins = 1 if scalar else 2 * (n + 1)
    bytes_per_row = (8 * d if groups > 1 else 0) + parts * bins * 8
    rows = min(stop - start, int(workspace_bytes) // bytes_per_row)
    if rows < 1:
        raise MemoryError(f"At least {bytes_per_row} workspace bytes required per XOR row.")
    threads = max(64, min(256, tile))
    first = _kernel(a.device.id, n, mixed, False, tile, 1, groups, threads, scalar)
    if groups > 1:
        last = _kernel(a.device.id, n, mixed, True, groups * stride, stride, parts, 256, scalar)
    # Never cross a state boundary unless all its rows fit in the workspace.
    states = min(batch, max(1, int(workspace_bytes) // (bytes_per_row * d)))
    capacity = states * rows
    scratch = cp.empty(capacity * (d // 2) if groups > 1 else 1, cp.complex128)
    partial = cp.empty((capacity, parts, bins), cp.float64)
    weights = cp.zeros((batch, bins), cp.float64)
    for b in range(0, batch, states):
        count = min(states, batch - b)
        for x in range(start, stop, rows):
            size = count * min(rows, stop - x)
            args = (a, scratch, partial, np.uint64(b * d + x))
            first((size * groups,), (threads,), args)
            if groups > 1:
                last((size * parts,), (256,), args)
            weights[b : b + count] += partial[:size].reshape(count, -1, bins).sum(axis=1)
    if row_range is not None:
        # Nonlinear observables require the sum over *all* XOR rows.
        return weights[0]
    weights /= d
    if single:
        weights = weights[0]
    if scalar:
        return weights[..., 0]
    second, fourth = weights[..., : n + 1], weights[..., n + 1 :]
    p, f = second.sum(axis=-1), fourth.sum(axis=-1)
    entropy = cp.log2(p) - cp.log2(f)
    return DeviceMoments(p, f, entropy, entropy + 2 * cp.log2(p), second, fourth)


@dataclass(frozen=True)
class DeviceSubsystems:
    """One CuPy vector per observable. Index by the bit mask of the retained sites."""

    purity: Any
    fourth_moment: Any
    sre2: Any
    witness2: Any


@dataclass(frozen=True)
class DeviceSupportMoments:
    """Device-resident sums of unnormalized Pauli powers, indexed by exact support."""

    qubits: int
    bins: Any

    def moments(self, probabilities: Any = ()) -> DeviceSubsystems:
        """Evaluate every mask after optional independent terminal depolarization.

        Provide one host probability per site, in qubit order, or an empty sequence
        for the original state. The weighted transform preserves the cached bins.
        """
        cp = _cupy()
        if self.bins.device.id != cp.cuda.Device().id:
            raise ValueError("Select the device holding the support table.")
        p = np.asarray(probabilities, dtype=np.float64)
        if p.shape not in ((0,), (self.qubits,)) or not np.all((p >= 0) & (p <= 1)):
            raise ValueError("Pass one finite depolarization probability per qubit.")
        s, f = self.bins.copy()
        for q in range(self.qubits):
            step = 1 << q
            # Normalize while adding each retained qubit. The high half already
            # includes this site's non-identity factors, the low half does not.
            a2 = (1 - float(p[q])) ** 2 if p.size else 1.0
            for row, weight in ((s, a2), (f, a2 * a2)):
                lo, hi = row.reshape(-1, 2, step).transpose(1, 0, 2)
                hi *= weight
                hi += lo
                hi *= 0.5
        logp = cp.log2(s)
        entropy = logp - cp.log2(f)
        return DeviceSubsystems(s, f, entropy, entropy + 2 * logp)


def support_moments(
    array: Any, *, validate: bool = True, workspace_bytes: int = 256 << 20
) -> DeviceSupportMoments:
    """Group one CUDA state vector or density matrix by exact Pauli support.

    The input is a contiguous complex128 device array. Up to 20 qubits are
    supported. Scratch and striped double-precision accumulators share the
    workspace budget. This excludes input, validation, backend reductions,
    result arrays and memory held in the allocator pool. The caller keeps
    the input alive until stream completion. Atomics can change rounding
    between runs. There is no CPU fallback and no gradient recording.
    """
    cp = _cupy()
    a = _input(cp, array)
    if a.ndim not in (1, 2) or (a.ndim == 2 and a.shape[0] != a.shape[1]):
        raise ValueError("Provide a state vector or a square density matrix.")
    d = a.shape[-1]
    n = d.bit_length() - 1
    if not 1 <= n <= 20 or d != 1 << n:
        raise ValueError("CUDA support tables require 1 to 20 qubits.")
    mixed = a.ndim == 2
    tile = min(2048, d // 2)
    groups = d // (2 * tile)
    scratch_bytes = (8 * d if groups > 1 else 0)
    budget = int(workspace_bytes)
    if budget < 16 * d + scratch_bytes:
        raise MemoryError("Workspace cannot hold one support table and one Walsh row.")
    if validate:
        _check(cp, a[None], mixed)
    stripes = 1
    while stripes < 32 and stripes * 32 * d <= budget - scratch_bytes:
        stripes *= 2
    rows = min(d, (budget - stripes * 16 * d) // scratch_bytes) if scratch_bytes else d
    scratch = cp.empty(rows * (d // 2), cp.complex128) if groups > 1 else np.uint64(0)
    bins = cp.zeros((stripes, 2, d), cp.float64)
    threads = max(64, min(256, tile))
    first = _kernel(a.device.id, n, mixed, False, tile, 1, groups, threads, False, stripes)
    if groups > 1:
        stride = min(256, 2048 // groups)
        parts = tile // stride
        last = _kernel(
            a.device.id, n, mixed, True, groups * stride, stride, parts, 256, False, stripes
        )
    for start in range(0, d, rows):
        count = min(rows, d - start)
        args = (a, scratch, bins, np.uint64(start))
        first((count * groups,), (threads,), args)
        if groups > 1:
            last((count * parts,), (256,), args)
    return DeviceSupportMoments(n, bins.sum(axis=0))


def subsystem_moments(
    array: Any, *, validate: bool = True, workspace_bytes: int = 256 << 20
) -> DeviceSubsystems:
    """Compute every reduced moment on CUDA, including the empty mask at index zero."""
    return support_moments(array, validate=validate, workspace_bytes=workspace_bytes).moments()
