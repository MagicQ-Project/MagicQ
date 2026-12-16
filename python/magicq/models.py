"""Spin Hamiltonians for ground-state searches."""

from __future__ import annotations

from typing import Any, overload

from ._core import OperatorMPO


@overload
def xxz(n: int, delta: float = 1.0, exchange: float = 1.0) -> OperatorMPO: ...


@overload
def xxz(n: int, delta: Any, exchange: float = 1.0) -> OperatorMPO | tuple[Any, ...]: ...


def xxz(n: int, delta: Any = 1.0, exchange: float = 1.0) -> OperatorMPO | tuple[Any, ...]:
    """Build an open XXZ spin chain, with spin operators equal to Pauli matrices divided by two.

    Positive exchange multiplies XX + YY + delta ZZ. A scalar
    PyTorch tensor for delta keeps the MPO differentiable on the
    tensor's device. Use ordinary numbers for the native OperatorMPO.
    """
    if hasattr(delta, "requires_grad") or hasattr(exchange, "requires_grad"):
        from .torch_sweeps import _scalar, xxz as torch_xxz

        # Putting the exchange on one boundary multiplies the whole MPO once.
        d = _scalar(delta, "delta", getattr(exchange, "device", None))
        strength = _scalar(exchange, "exchange", d.device)
        tensors = torch_xxz(n, d)
        return (tensors[0] * strength, *tensors[1:])
    return OperatorMPO.xxz(n, delta, exchange)


def ising(n: int, field: float, exchange: float = 1.0, periodic: bool = False) -> OperatorMPO:
    """Build the transverse-field Ising chain with negative XX and Z terms."""
    return OperatorMPO.ising(n, field, exchange, periodic)
