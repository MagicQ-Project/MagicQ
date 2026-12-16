"""Explicit, synchronous multi-GPU measurements on host inputs.

One worker per CUDA device. A single state is replicated and its XOR rows
partitioned. Independent samples are scattered without replication.
"""

from __future__ import annotations

import math
import operator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, fields
from typing import Any, Callable, TypeVar
from collections.abc import Sequence

import numpy as np

from . import _core, gpu

_T = TypeVar("_T")


@dataclass(frozen=True)
class HostMoments:
    """Host scalars or arrays in input order, plus histograms by Pauli weight."""

    purity: Any
    fourth_moment: Any
    sre2: Any
    witness2: Any
    weight_second: Any
    weight_fourth: Any


def _parts(size: int, count: int) -> list[tuple[int, int]]:
    if not 1 <= count <= size:
        raise ValueError("Choose at most one device per XOR row or batch sample.")
    return [(i * size // count, (i + 1) * size // count) for i in range(count)]


def _devices(visible: int, devices: Sequence[int] | None, size: int) -> tuple[int, ...]:
    if devices is None:
        devices = range(min(visible, size))
    ids = tuple(operator.index(i) for i in devices)
    if not ids or len(set(ids)) != len(ids) or any(i < 0 or i >= visible for i in ids):
        raise ValueError("Choose distinct, visible CUDA device indices.")
    return ids


def _run(
    cp: Any, devices: Sequence[int] | None, size: int, fn: Callable[[int, int], _T]
) -> list[_T]:
    ids = _devices(cp.cuda.runtime.getDeviceCount(), devices, size)
    ranges = _parts(size, len(ids))

    def worker(i: int) -> _T:
        with cp.cuda.Device(ids[i]), cp.cuda.Stream(non_blocking=True) as stream:
            try:
                return fn(*ranges[i])
            finally:
                stream.synchronize()

    if len(ids) == 1:
        return [worker(0)]
    with ThreadPoolExecutor(max_workers=len(ids), thread_name_prefix="magicq") as pool:
        return list(pool.map(worker, range(len(ids))))


def _host(state: Any, kind: str | None) -> Any:
    if kind is None:
        if isinstance(state, _core.State):
            state = state.amplitudes()
        elif isinstance(state, _core.Density):
            state = state.elements()
    if not isinstance(state, np.ndarray) or state.dtype != np.complex128:
        raise TypeError("Expected host NumPy complex128 data.")
    single = kind is None
    if single:
        kind = "state" if state.ndim == 1 else "density"
    mixed = kind == "density"
    if (
        kind not in ("state", "density")
        or state.ndim != 2 + mixed - single
        or not state.size
        or (mixed and state.shape[-2] != state.shape[-1])
    ):
        raise ValueError("Expected one vector, one density matrix or a matching nonempty batch.")
    d = state.shape[-1]
    if not 2 <= d <= 2**22 or d & (d - 1):
        raise ValueError("Expected a power-of-two dimension from 2 to 2**22.")
    return np.ascontiguousarray(state)


def _merge(parts: list[Any], d: int) -> HostMoments:
    # Identity is isolated in bin zero. Do not combine logs or witnesses.
    bins = np.array([math.fsum(col) / d for col in zip(*parts)])
    second, fourth = np.split(bins, 2)
    p, f = math.fsum(second), math.fsum(fourth)
    s = math.log2(p) - math.log2(f)
    return HostMoments(p, f, s, s + 2 * math.log2(p), second, fourth)


def _split(
    state: Any, devices: Sequence[int] | None, validate: bool, workspace_bytes: int, scalar: bool
) -> list[Any]:
    cp = gpu._cupy()

    def shard(lo: int, hi: int) -> Any:
        # Physicality checks are needed only once for a replicated input.
        data = cp.asarray(state)
        return cp.asnumpy(
            gpu._compute(
                data, None, validate and lo == 0, workspace_bytes, scalar, row_range=(lo, hi)
            )
        )

    return _run(cp, devices, state.shape[-1], shard)


def moments(
    state: Any,
    *,
    devices: Sequence[int] | None = None,
    validate: bool = True,
    workspace_bytes: int = 256 << 20,
) -> HostMoments:
    """Split one host state by XOR mask and return exact weight spectra.

    Pass a State, Density or NumPy complex128 array. Every selected CUDA device
    needs room for the entire input plus its own workspace. Device indices are
    process-local. By default use all visible devices up to the number of rows.
    """
    a = _host(state, None)
    return _merge(_split(a, devices, validate, workspace_bytes, False), a.shape[-1])


def fourth_moment(
    state: Any,
    *,
    devices: Sequence[int] | None = None,
    validate: bool = True,
    workspace_bytes: int = 256 << 20,
) -> float:
    """Scalar-only path. Communicate just one partial sum per device after upload."""
    a = _host(state, None)
    sums = _split(a, devices, validate, workspace_bytes, True)
    return math.fsum(s[0] for s in sums) / int(a.shape[-1])


def batch_moments(
    batch: Any,
    *,
    kind: str,
    devices: Sequence[int] | None = None,
    validate: bool = True,
    workspace_bytes: int = 256 << 20,
) -> HostMoments:
    """Distribute independent NumPy samples, preserving their input order.

    Use kind='state' for (B,d) or kind='density' for (B,d,d). The workspace
    budget applies per device, excluding its share of the input and output.
    """
    a = _host(batch, kind)
    cp = gpu._cupy()

    def shard(lo: int, hi: int) -> Any:
        data = cp.asarray(a[lo:hi])
        result = gpu.moments(data, kind=kind, validate=validate, workspace_bytes=workspace_bytes)
        return [cp.asnumpy(getattr(result, f.name)) for f in fields(HostMoments)]

    chunks = _run(cp, devices, len(a), shard)
    return HostMoments(*(np.concatenate(col) for col in zip(*chunks)))


@dataclass(frozen=True)
class MomentShard:
    """Unnormalized Pauli weight sums for a half-open XOR interval on one worker.

    This is a JSON-compatible record via dataclasses.asdict. The digest identifies
    the exact complex128 input including its shape, not the worker hardware.
    """

    dimension: int
    input_sha256: str
    start: int
    stop: int
    bins: tuple[float, ...]


def moment_shard(
    state: Any,
    rank: int,
    workers: int,
    *,
    validate: bool = True,
    workspace_bytes: int = 256 << 20,
) -> MomentShard:
    """Compute one disjoint part of a transform on the current CUDA device.

    Each independent process supplies the same host state and worker count,
    with a distinct zero-based rank. Transport the records in any order and
    call merge_shards on a CPU. Each GPU must fit a full copy of the input.
    """
    import hashlib

    a = _host(state, None)
    rank, workers = operator.index(rank), operator.index(workers)
    d = a.shape[-1]
    if not 0 <= rank < workers <= d:
        raise ValueError("Require 0 <= rank < workers <= dimension.")
    lo, hi = rank * d // workers, (rank + 1) * d // workers
    digest = hashlib.sha256(repr(a.shape).encode("ascii"))
    digest.update(memoryview(a).cast("B"))
    cp = gpu._cupy()
    values = gpu._compute(cp.asarray(a), None, validate, workspace_bytes, False, row_range=(lo, hi))
    return MomentShard(d, digest.hexdigest(), lo, hi, tuple(map(float, values.get())))


def merge_shards(shards: Sequence[MomentShard]) -> HostMoments:
    """Merge a complete disjoint cover of one input, on a host with or without CUDA."""
    if not shards:
        raise ValueError("No moment shards supplied.")
    d = operator.index(shards[0].dimension)
    key = shards[0].input_sha256
    if not (2 <= d <= 2**22 and d & (d - 1) == 0):
        raise ValueError("Invalid input dimension.")
    if len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
        raise ValueError("Invalid input digest.")
    end = 0
    bins = []
    for r in sorted(shards, key=lambda item: item.start):
        if r.dimension != d or r.input_sha256 != key:
            raise ValueError("Shards describe different inputs.")
        lo, hi = operator.index(r.start), operator.index(r.stop)
        if lo != end or not lo < hi <= d:
            raise ValueError("Overlapping or missing XOR intervals.")
        end = hi
        b = np.asarray(r.bins, dtype=np.float64)
        if b.shape != (2 * d.bit_length(),) or not np.isfinite(b).all() or (b < 0).any():
            raise ValueError("Invalid moment bins.")
        bins.append(b)
    if end != d:
        raise ValueError("Incomplete XOR coverage.")
    if not np.allclose(np.sum(bins, axis=0)[[0, d.bit_length()]], 1, rtol=1e-7, atol=0):
        raise ValueError("Inconsistent identity bin for normalized input.")
    return _merge(bins, d)
