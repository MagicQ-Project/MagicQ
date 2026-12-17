"""Model-driven DMRG and hardware diagnostics."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from importlib import import_module
from math import isfinite
from operator import index
import platform
from typing import TYPE_CHECKING, Any, overload

from . import _core

if TYPE_CHECKING:
    from . import gpu_sweeps, torch_sweeps

_CUDA_HINT = "Install magicq[cuda12] or magicq[cuda13] for your NVIDIA runtime."
_HIP_HINT = "Install a HIP build of CuPy for ROCm."


def diagnostics() -> dict[str, Any]:
    """Probe optional backends on request and return a JSON-compatible report.

    Driver visibility alone does not validate numerical kernels.
    """
    info: dict[str, Any] = {
        "magicq": _core.__version__,
        "python": platform.python_version(),
        "system": platform.system(),
        "machine": platform.machine(),
        "numpy": import_module("numpy").__version__,
        "cpu": True,
    }
    try:
        cp = import_module("cupy")
        runtime = cp.cuda.runtime
        info["cupy"] = {
            "version": cp.__version__,
            "backend": "rocm" if runtime.is_hip else "cuda",
            "devices": [
                runtime.getDeviceProperties(i)["name"].decode(errors="replace")
                for i in range(runtime.getDeviceCount())
            ],
        }
    except Exception as exc:
        info["cupy"] = {"error": str(exc), "hint": _CUDA_HINT + " " + _HIP_HINT}
    try:
        torch = import_module("torch")
        info["torch"] = {
            "version": str(torch.__version__),
            "cuda": torch.version.cuda,
            "hip": torch.version.hip,
            "devices": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
            "metal": torch.backends.mps.is_available(),
        }
    except Exception as exc:
        info["torch"] = {"error": str(exc), "hint": "Install PyTorch for your device."}
    return info


@dataclass(frozen=True)
class DMRGResult:
    """State and diagnostics from a model-based DMRG calculation.

    Inspect raw.sweep_energies and the discarded weights in raw before
    interpreting a local observable. Treat the state as read-only.
    """

    raw: _core.GroundState | gpu_sweeps.GroundState | torch_sweeps.GroundState
    device: str
    sites: int

    @property
    def state(self) -> Any:
        """MPS, GpuMPS or tuple of differentiable site tensors."""
        return self.raw.state

    @property
    def energy(self) -> Any:
        """Final total energy, retaining gradients for a PyTorch calculation."""
        return self.raw.sweep_energies[-1]

    def entanglement(self, prefix: int | None = None) -> Any:
        """Von Neumann entropy in bits after prefix sites, defaulting to half the chain."""
        cut = self.sites // 2 if prefix is None else index(prefix)
        if not 0 < cut < self.sites:
            raise ValueError("Cut after at least one site and before the last site.")
        if isinstance(self.state, _core.MPS):
            return self.state.entanglement_entropy(cut)
        # The backward sweep leaves an orthonormal right basis. Contract
        # only the left Gram matrix, whose eigenvalues are Schmidt weights.
        torch = self.device == "torch"
        xp = import_module("torch" if torch else "cupy")
        chain = self.state if torch else self.state._sites
        gram = chain[0].new_ones((1, 1)) if torch else xp.ones((1, 1), dtype=xp.complex128)
        for a in chain[:cut]:
            cols = a.reshape(-1, a.shape[-1])
            gram = cols.conj().T @ (gram @ a.reshape(a.shape[0], -1)).reshape(cols.shape)
        p = xp.linalg.eigvalsh(gram)
        p = p.clamp_min(0) if torch else xp.maximum(p, 0)
        p = p / p.sum()
        tiny = xp.finfo(p.dtype).tiny
        return -(p * xp.log2(p.clamp_min(tiny) if torch else xp.maximum(p, tiny))).sum()

    def witness2(self, sites: Sequence[int] | None = None) -> Any:
        """Return the mixed-state witness on one or two sites, as in magic()."""
        return self.magic(sites)

    def magic(self, sites: Sequence[int] | None = None) -> Any:
        """Mixed-state witness W2 in bits for one or two sites, default center pair.

        A positive value beyond numerical uncertainty certifies magic.
        A nonpositive value is inconclusive. For whole-chain sampling
        use the native MPS method sample_sre2.
        """
        mid = self.sites // 2
        keep = [mid - 1, mid] if sites is None else [index(i) for i in sites]
        if (
            len(keep) not in (1, 2)
            or len(set(keep)) != len(keep)
            or any(i < 0 or i >= self.sites for i in keep)
        ):
            raise ValueError("Select one or two distinct sites in the chain.")
        if self.device == "torch":
            from .torch_mps import reduced

            rho = reduced(self.state, keep)
            xp = import_module("torch")
            check = rho.detach()
        elif isinstance(self.state, _core.MPS):
            # The array overload rechecks trace, Hermiticity and positivity.
            return _core.moments(self.state.reduced(keep).elements()).witness2
        else:
            rho = self.state.reduced(keep)
            xp = import_module("cupy")
            check = rho
        if not bool(
            (abs(check.trace() - 1) < 1e-9)
            & (abs(check - check.conj().T).max() < 1e-9)
            & (xp.linalg.eigvalsh(check).min() >= -1e-10)
        ):
            raise ArithmeticError("Invalid reduced density matrix.")
        from .measurements import measure

        if self.device == "rocm":
            return _core.moments(rho.get()).witness2
        return measure(rho, device=self.device).witness2


@overload
def dmrg(
    hamiltonian: _core.OperatorMPO, initial: _core.MPS, options: _core.DmrgOptions = ...
) -> _core.GroundState: ...


@overload
def dmrg(
    hamiltonian: _core.OperatorMPO | tuple[Any, ...],
    initial: _core.MPS | None = None,
    *,
    chi: int,
    sweeps: int = ...,
    device: str = ...,
    cutoff: float = ...,
    tolerance: float = ...,
) -> DMRGResult: ...


@overload
def dmrg(
    hamiltonian: _core.OperatorMPO | tuple[Any, ...],
    initial: None = None,
    *,
    sweeps: int = ...,
    device: str = ...,
    cutoff: float = ...,
    tolerance: float = ...,
) -> DMRGResult: ...


def dmrg(
    hamiltonian: _core.OperatorMPO | tuple[Any, ...],
    initial: _core.MPS | None = None,
    options: _core.DmrgOptions | None = None,
    *,
    chi: int | None = None,
    sweeps: int | None = None,
    device: str | None = None,
    cutoff: float | None = None,
    tolerance: float | None = None,
) -> _core.GroundState | DMRGResult:
    """Run two-site DMRG on a spin chain.

    An explicit initial state without new keywords preserves the native API.
    The model interface uses an alternating product state, bond cap 64,
    six sweeps, cutoff 1e-12 and solver tolerance 1e-10 by default.
    Auto selects C++ on CPU for an OperatorMPO or follows a PyTorch MPO.
    Select cuda, rocm or numpy for the corresponding array solver.
    PyTorch uses a fixed sweep count. Other solvers may stop early.
    """
    native = isinstance(hamiltonian, _core.OperatorMPO)
    if options is not None or (native and initial is not None and chi is None):
        if any(x is not None for x in (chi, sweeps, device, cutoff, tolerance)):
            raise TypeError("Use chi with an initial state. Keep DmrgOptions for native calls.")
        if not isinstance(hamiltonian, _core.OperatorMPO) or initial is None:
            raise TypeError("DmrgOptions requires an OperatorMPO and initial MPS.")
        if options is None:
            return _core.dmrg(hamiltonian, initial)
        return _core.dmrg(hamiltonian, initial, options)

    if device is None or device == "auto":
        device = "cpu" if native else "torch"
    if device not in ("cpu", "cuda", "numpy", "rocm", "torch"):
        raise ValueError("Choose auto, cpu, cuda, numpy, rocm or torch.")
    if isinstance(hamiltonian, _core.OperatorMPO):
        n = hamiltonian.qubits()
    elif (
        isinstance(hamiltonian, tuple) and hamiltonian and hasattr(hamiltonian[0], "requires_grad")
    ):
        n = len(hamiltonian)
        if device != "torch":
            raise ValueError("Use device='torch' or 'auto' with a PyTorch MPO.")
    else:
        raise TypeError("Supply an OperatorMPO or a tuple of PyTorch tensors.")
    cap = 64 if chi is None else index(chi)
    count = 6 if sweeps is None else index(sweeps)
    loss = 1e-12 if cutoff is None else float(cutoff)
    tol = 1e-10 if tolerance is None else float(tolerance)
    if n < 2 or cap < 1 or count < 1:
        raise ValueError("Use at least two sites, positive chi and positive sweeps.")
    if not 0 <= loss < 1 or not isfinite(tol) or not 0 < tol < 1:
        raise ValueError("Require 0 <= cutoff < 1 and 0 < tolerance < 1.")
    if initial is None:
        initial = _core.MPS.product(("01" * ((n + 1) // 2))[:n])
    elif not isinstance(initial, _core.MPS) or initial.qubits() != n:
        raise ValueError("The initial MPS must match the model size.")
    if device == "torch":
        from . import torch_sweeps

        graph = torch_sweeps.dmrg(
            hamiltonian, initial, sweeps=count, max_bond=cap, cutoff=loss, tolerance=tol
        )
        return DMRGResult(graph, device, n)
    if not isinstance(hamiltonian, _core.OperatorMPO):
        raise TypeError("Use an OperatorMPO for the selected backend.")
    if device == "cpu":
        opt = _core.DmrgOptions(count, 32, tol, _core.Truncation(cap, loss))
        return DMRGResult(_core.dmrg(hamiltonian, initial, opt), device, n)
    from . import gpu_sweeps

    if device != "numpy":
        try:
            xp = gpu_sweeps._backend(device)
            if not xp.cuda.runtime.getDeviceCount():
                raise RuntimeError("No GPU detected.")
        except Exception as exc:
            hint = _HIP_HINT if device == "rocm" else _CUDA_HINT
            raise RuntimeError(f"Cannot use {device}. {hint} Check mq.diagnostics().") from exc
    run = gpu_sweeps.dmrg(
        hamiltonian, initial, sweeps=count, max_bond=cap, cutoff=loss, tolerance=tol, backend=device
    )
    return DMRGResult(run, device, n)
