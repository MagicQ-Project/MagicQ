"""Portable measurements. Only explicit transfers move an input across devices."""

from __future__ import annotations

from dataclasses import dataclass

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np
    from .gpu import DeviceMoments
    from .torch import TensorMoments

from . import _core


def measure(
    state: Any, *, device: str = "auto", threads: int = 0, workspace_bytes: int = 256 << 20
) -> _core.Moments | DeviceMoments | TensorMoments:
    """Evaluate one pure or mixed state on its existing device.

    CPU inputs may be State, Density or C-order complex128 NumPy data.
    CUDA inputs may be CuPy, PyTorch or JAX complex128 buffers on the active
    CUDA device. CUDA results stay on that device. Explicit cuda also accepts
    CPU input and transfers it once. Threads are a CPU-only setting.

    With device='torch', keep a PyTorch tensor and its gradients on its
    original device. Auto uses this path for differentiable tensors, Torch
    CPU, Metal and ROCm. Detached NVIDIA complex128 uses the CuPy fast path.
    For precise control of Torch tiling use magicq.torch.moments(rows=...).
    """
    if device not in ("cpu", "cuda", "auto", "torch"):
        raise ValueError("Choose auto, cpu, cuda or torch.")
    # Torch tensors on MPS may not expose a usable DLPack device code.
    if device == "torch" or (
        device == "auto" and hasattr(state, "requires_grad") and hasattr(state, "device")
    ):
        from . import torch as mt

        t = mt._torch()
        if not isinstance(state, t.Tensor):
            raise TypeError("Use a PyTorch tensor with device='torch'.")
        if (
            device == "torch"
            or state.requires_grad
            or state.device.type != "cuda"
            or t.version.hip
            or state.dtype != t.complex128
            or not state.is_contiguous()
        ):
            if threads or workspace_bytes != 256 << 20:
                raise ValueError(
                    "For PyTorch use magicq.torch.moments with rows to control tiling."
                )
            return mt.moments(state)
    location = getattr(state, "__dlpack_device__", lambda: (1, 0))()[0]
    if location not in (1, 2):
        raise ValueError("Use a CPU or NVIDIA CUDA buffer.")
    if device == "cpu" and location != 1:
        raise ValueError("Copy device input to NumPy explicitly for CPU execution.")
    if device == "cuda" or (location == 2 and device == "auto"):
        if threads:
            raise ValueError("threads is a CPU option.")
        from . import gpu

        if location == 1:
            cp = gpu._cupy()
            if isinstance(state, _core.State):
                state = state.amplitudes()
            elif isinstance(state, _core.Density):
                state = state.elements()
            state = cp.asarray(state)
        return gpu.moments(state, workspace_bytes=workspace_bytes)
    return _core.moments(state, threads=threads)


@dataclass(frozen=True)
class NoiseScan:
    """Host arrays indexed by noise probability. Positive witness2 certifies magic."""

    p: np.ndarray[Any, np.dtype[np.float64]]
    purity: np.ndarray[Any, np.dtype[np.float64]]
    fourth_moment: np.ndarray[Any, np.dtype[np.float64]]
    witness2: np.ndarray[Any, np.dtype[np.float64]]
    backend: str


def noise_scan(state: Any, p: Any, *, device: str = "auto", threads: int = 0) -> NoiseScan:
    """Scan independent local depolarization after preparation, once on each site.

    The same parameter p attenuates every nonidentity local Pauli by 1-p.
    This shortcut does not implement noise interleaved with gates. A negative
    witness is inconclusive. Only the two small weight spectra return to CPU.
    """
    import numpy as np

    p = np.asarray(p, dtype=np.float64)
    if p.ndim != 1 or not p.size or not (np.isfinite(p) & (p >= 0) & (p <= 1)).all():
        raise ValueError("Provide a nonempty vector of probabilities in [0, 1].")
    m = measure(state, device=device, threads=threads)
    from .torch import TensorMoments

    w2, w4 = m.weight_second, m.weight_fourth
    backend = "cpu"
    if isinstance(m, TensorMoments):
        w2, w4 = m.weight_second, m.weight_fourth
        if w2.requires_grad:
            raise ValueError(
                "noise_scan returns NumPy. Use magicq.torch.depolarize to keep gradients."
            )
        backend = str(w2.device)
        w2, w4 = w2.cpu().numpy(), w4.cpu().numpy()
    elif not isinstance(m, _core.Moments):
        w2, w4 = m.weight_second.get(), m.weight_fourth.get()
        backend = "cuda"
    attenuation = (1 - p) ** 2
    purity = np.polynomial.polynomial.polyval(attenuation, w2)
    fourth = np.polynomial.polynomial.polyval(attenuation**2, w4)
    return NoiseScan(p.copy(), purity, fourth, 3 * np.log2(purity) - np.log2(fourth), backend)
