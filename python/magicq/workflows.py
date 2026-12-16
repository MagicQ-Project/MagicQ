"""Finite spin chains, deterministic restarts and TeNPy interchange."""

from __future__ import annotations

from dataclasses import dataclass
import json
from math import isfinite, prod
import os
from pathlib import Path
import tempfile
from typing import Any, Union
from zipfile import BadZipFile, ZIP_STORED, ZipFile

import numpy as np

from ._core import MPS, Truncation, __version__, tebd_xxz

__all__ = ["MPSCheckpoint", "from_tenpy", "load_mps", "run_xxz", "save_mps"]

_FORMAT = "magicq.mps/1"
_DTYPE = np.dtype("<c16")
_HEADER_LIMIT = 16 * 1024 * 1024
_RNGS = {"PCG64", "PCG64DXSM"}
_Path = Union[os.PathLike[str], str]


def _count(value: int, name: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _check_budget(nbytes: int, limit: int | None) -> None:
    if limit is not None and nbytes > _count(limit, "max_bytes"):
        raise MemoryError(f"Site tensors require {nbytes} bytes, exceeding max_bytes={limit}")


def from_tenpy(
    psi: Any, *, basis: tuple[str, str] = ("up", "down"), max_bytes: int | None = None
) -> MPS:
    """Copy a normalized finite TeNPy spin-1/2 MPS in canonical form.

    Site i stays at i. The first basis label is MagicQ bit 0, the second
    bit 1. TeNPy may reorder local levels under charge conservation. Labels
    are resolved independently on each site. MagicQ stores dense site
    tensors, so conserved charge blocks are expanded locally. max_bytes
    bounds one copy of these complex128 tensors, excluding scratch space.
    """
    if getattr(psi, "bc", None) != "finite" or not psi.L:
        raise ValueError("Expected a finite TeNPy MPS with open boundaries")
    if len(basis) != 2 or basis[0] == basis[1]:
        raise ValueError("basis must give two distinct physical labels")
    if any(form is None for form in psi.form):
        raise ValueError("Call canonical_form() on a copy of the TeNPy state before importing")
    norm = complex(psi.norm)
    if not isfinite(abs(norm)) or abs(abs(norm) - 1) > 1e-10:
        raise ValueError("The TeNPy state must have unit norm")
    orders = []
    nbytes = 0
    for i, site in enumerate(psi.sites):
        # Inspect native shapes before expanding any block-sparse tensors.
        tensor = psi.get_B(i, form=None)
        if set(tensor.get_leg_labels()) != {"vL", "p", "vR"} or site.dim != 2:
            raise ValueError(f"Expected a two-level site with legs vL, p, vR at site {i}")
        try:
            order = [site.state_labels[label] for label in basis]
        except KeyError as exc:
            raise ValueError(f"Unknown local basis at site {i}: {basis}") from exc
        if sorted(order) != [0, 1]:
            raise ValueError(f"Invalid local basis at site {i}")
        orders.append(order)
        nbytes += prod(map(int, tensor.shape)) * _DTYPE.itemsize
    _check_budget(nbytes, max_bytes)
    tensors = []
    for i, order in enumerate(orders):
        # In B form each internal Schmidt spectrum appears exactly once.
        b = psi.get_B(i, form="B").transpose(["vL", "p", "vR"]).to_ndarray()
        tensors.append(np.ascontiguousarray(b[:, order, :], dtype=np.complex128))
    tensors[0] *= norm
    return MPS(tensors)


@dataclass(frozen=True)
class MPSCheckpoint:
    """An independent MPS and the run context recorded at a step boundary."""

    state: MPS
    step: int
    metadata: dict[str, Any]
    rng: np.random.Generator | None
    version: str


def _generator(data: dict[str, Any] | None) -> np.random.Generator | None:
    if data is None:
        return None
    if not isinstance(data, dict) or data.get("bit_generator") not in _RNGS:
        raise ValueError("Use a NumPy Generator with PCG64 or PCG64DXSM")
    bitgen = getattr(np.random, data["bit_generator"])(0)
    # Check ranges before handing externally supplied integers to NumPy.
    for k in ("state", "inc"):
        if _count(data["state"][k], k) >= (1 << 128):
            raise ValueError("Invalid PCG state")
    if (
        data["state"]["inc"] % 2 != 1
        or _count(data["has_uint32"], "has_uint32") > 1
        or _count(data["uinteger"], "uinteger") >= (1 << 32)
    ):
        raise ValueError("Invalid PCG state")
    bitgen.state = data
    return np.random.Generator(bitgen)


def save_mps(
    path: _Path,
    state: MPS,
    *,
    step: int = 0,
    metadata: dict[str, Any] | None = None,
    rng: np.random.Generator | None = None,
) -> None:
    """Atomically save a state, JSON metadata and optional NumPy PCG stream.

    Use a single writer. An interrupted write leaves the last complete
    checkpoint intact. Use the same NumPy version for RNG reproducibility.
    """
    path = Path(path)
    step = _count(step, "step")
    if metadata is None:
        metadata = {}
    if not isinstance(metadata, dict):
        raise TypeError("metadata must be a JSON object")
    stream = None if rng is None else dict(rng.bit_generator.state)
    _generator(stream)  # Reject unsupported streams before replacing an existing save.
    tensors = state.tensors()
    header = json.dumps(
        dict(
            format=_FORMAT,
            magicq=__version__,
            numpy=np.__version__,
            step=step,
            metadata=metadata,
            rng=stream,
            bonds=[int(a.shape[2]) for a in tensors],
        ),
        allow_nan=False,
        separators=(",", ":"),
    ).encode()
    if len(header) > _HEADER_LIMIT:
        raise ValueError("Checkpoint header exceeds 16 MiB")
    tmp = tempfile.NamedTemporaryFile(dir=path.parent, prefix=".magicq-", delete=False)
    try:
        with tmp:
            with ZipFile(tmp, "w") as z:
                z.writestr("metadata.json", header)
                for i, a in enumerate(tensors):
                    z.writestr(f"sites/{i}", a.astype(_DTYPE, copy=False).tobytes())
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def load_mps(path: _Path, *, max_bytes: int | None = None) -> MPSCheckpoint:
    """Validate the archive, then reconstruct a normalized open chain.

    max_bytes bounds one set of raw site tensors. The MPS constructor
    copies and canonicalizes them. No Python objects are unpickled.
    """
    try:
        with ZipFile(path, "r") as z:
            member = z.getinfo("metadata.json")
            if member.file_size > _HEADER_LIMIT or member.compress_type != ZIP_STORED:
                raise ValueError("Invalid checkpoint header")
            header = json.loads(z.read(member))
            if not isinstance(header, dict) or header.get("format") != _FORMAT:
                raise ValueError("Unsupported MPS checkpoint format")
            step = _count(header["step"], "step")
            version = header["magicq"]
            metadata = header["metadata"]
            if not isinstance(version, str) or not isinstance(metadata, dict):
                raise ValueError("Invalid checkpoint metadata")
            json.dumps(metadata, allow_nan=False)
            rng = _generator(header["rng"])
            bonds = header["bonds"]
            if not isinstance(bonds, list) or not bonds or bonds[-1] != 1:
                raise ValueError("Expected an open chain")
            if len(z.infolist()) != len(bonds) + 1:
                raise ValueError("Unexpected checkpoint member count")
            shapes = []
            nbytes = 0
            left = 1
            for i, right in enumerate(bonds):
                right = _count(right, "bond", 1)
                size = left * right * 2 * _DTYPE.itemsize
                member = z.getinfo(f"sites/{i}")
                if member.compress_type != ZIP_STORED or member.file_size != size:
                    raise ValueError(f"Invalid tensor size at site {i}")
                nbytes += size
                shapes.append((left, 2, right))
                left = right
            _check_budget(nbytes, max_bytes)
            tensors = []
            for i, shape in enumerate(shapes):
                a = np.frombuffer(z.read(f"sites/{i}"), dtype=_DTYPE).reshape(shape)
                if not np.isfinite(a).all():
                    raise ValueError(f"Nonfinite data at site {i}")
                tensors.append(a.astype(np.complex128, copy=False))
            return MPSCheckpoint(MPS(tensors), step, metadata, rng, version)
    except (BadZipFile, KeyError, TypeError, OverflowError, EOFError) as exc:
        raise ValueError("Corrupt MPS checkpoint") from exc


def run_xxz(
    path: _Path,
    *,
    until: int,
    initial: MPS | None = None,
    dt: float | None = None,
    delta: float | None = None,
    exchange: float | None = None,
    truncation: Truncation | None = None,
    every: int = 10,
) -> MPSCheckpoint:
    """Start or resume open-chain XXZ TEBD up to an absolute step.

    Supply initial and dt for a new file. For a restart, omit initial and
    reuse the saved parameters. Any overrides must agree with the file.
    Progress is saved every 'every' steps and after the final step.
    """
    until = _count(until, "until", 1)
    every = _count(every, "every", 1)
    path = Path(path)
    old = None
    if initial is None:
        old = load_mps(path)
        if old.metadata.get("method") != "tebd_xxz" or old.version != __version__:
            raise ValueError("Expected an XXZ restart from this MagicQ version")
        config = old.metadata.get("parameters", {})
        expected = {"dt", "delta", "exchange", "max_bond", "cutoff"}
        if (
            not isinstance(config, dict)
            or set(config) != expected
            or any(type(v) not in (float, int) or not isfinite(v) for v in config.values())
            or not 0 <= config["cutoff"] < 1
        ):
            raise ValueError("Invalid XXZ parameters")
        _count(config["max_bond"], "max_bond")
    else:
        if path.exists():
            raise FileExistsError("Omit initial to resume, or choose a new checkpoint path")
        if dt is None:
            raise ValueError("Supply dt for a new XXZ evolution")
        config = {}

    if truncation is None:
        truncation = Truncation(config.get("max_bond", 64), config.get("cutoff", 1e-12))
    parameters: dict[str, Any] = dict(
        dt=config.get("dt") if dt is None else float(dt),
        delta=config.get("delta", 1.0) if delta is None else float(delta),
        exchange=config.get("exchange", 1.0) if exchange is None else float(exchange),
        max_bond=truncation.max_bond,
        cutoff=truncation.cutoff,
    )
    if old is None:
        assert initial is not None
        state, step = initial, 0
        meta: dict[str, Any] = dict(
            method="tebd_xxz",
            parameters=parameters,
            energies=[],
            discarded_weight_sum=0.0,
            largest_bond=1,
        )
    else:
        state, step, meta = old.state, old.step, old.metadata
        if parameters != config:
            raise ValueError("Changed XXZ parameters on restart")
        energies = meta.get("energies")
        discarded = meta.get("discarded_weight_sum")
        if (
            not isinstance(energies, list)
            or len(energies) != step + 1
            or any(type(v) not in (float, int) or not isfinite(v) for v in energies)
            or not isinstance(discarded, (float, int))
            or isinstance(discarded, bool)
            or not isfinite(discarded)
            or discarded < 0
        ):
            raise ValueError("Invalid saved XXZ history")
        _count(meta.get("largest_bond", 0), "largest_bond", 1)
        if until < step:
            raise ValueError("until precedes the saved step")
        if until == step:
            return old
        del old  # Release the original chain once the first resumed segment finishes.

    while step < until:
        count = min(every, until - step)
        result = tebd_xxz(
            state, parameters["dt"], count, parameters["delta"], parameters["exchange"], truncation
        )
        meta["energies"].extend(result.energies[1 if step else 0 :])
        meta["discarded_weight_sum"] += result.discarded_weight_sum
        meta["largest_bond"] = max(meta["largest_bond"], result.largest_bond)
        step += count
        state = result.state
        save_mps(path, state, step=step, metadata=meta)
    return MPSCheckpoint(state, step, meta, None, __version__)
