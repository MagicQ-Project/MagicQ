"""Differentiable open-chain contractions without SVD or dense state expansion."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from functools import lru_cache
from importlib import import_module
from math import isqrt
from typing import Any

from .torch import _device, _torch, witness2


def _chain(
    t: Any, tensors: Iterable[Any], sites: int | Iterable[int]
) -> tuple[list[Any], tuple[int, ...]]:
    a = list(tensors)
    bond = 1
    for v in a:
        _device(t, v)
        if v.device != a[0].device or v.dtype != a[0].dtype:
            raise TypeError("All site tensors must share one device and dtype.")
        if v.ndim != 3 or v.shape[:2] != (bond, 2) or v.shape[-1] < 1:
            raise ValueError(f"Expected shape ({bond}, 2, right) with right >= 1.")
        bond = v.shape[-1]
    if not a or bond != 1:
        raise ValueError("Expected a nonempty open chain with boundary bonds of one.")
    q = (sites,) if isinstance(sites, int) else tuple(sites)
    if (
        len(q) not in (1, 2)
        or any(type(i) is not int or not 0 <= i < len(a) for i in q)
        or len(set(q)) != len(q)
    ):
        raise ValueError("Select one site or two distinct sites in the chain.")
    return a, q


def _scaled(x: Any) -> Any:
    # Scalar gauge choices cancel when normalizing the final density. Keeping
    # them outside the graph also avoids derivatives of the max at ties.
    return x / x.detach().abs().amax()


def _transfer(env: Any, ket: Any, bra: Any, left: bool) -> Any:
    dl, _, dr = ket.shape
    if left:
        # Store bra before ket. Both products can then use a contiguous view
        # of the site, even between retained physical indices.
        tmp = env.reshape(-1, dl) @ ket.reshape(dl, 2 * dr)
        return bra.reshape(2 * dl, dr).mH @ tmp.reshape(*env.shape[:-2], 2 * dl, dr)
    tmp = ket.reshape(2 * dl, dr) @ env
    return tmp.reshape(dl, 2 * dr) @ bra.reshape(dl, 2 * dr).mH


def _hermitian(x: Any) -> Any:
    return (x + x.mH) * 0.5


@lru_cache(maxsize=1)
def _single_op() -> Any:
    t = _torch()

    class Single(t.autograd.Function):  # type: ignore[misc, name-defined]
        """Adjoint of a closed transfer. Save only the input environment and site."""

        generate_vmap_rule = True

        @staticmethod
        def forward(env: Any, v: Any, left: bool) -> Any:
            return _hermitian(_transfer(env, v, v, left))

        @staticmethod
        def setup_context(ctx: Any, inputs: tuple[Any, Any, bool], output: Any) -> None:
            env, v, ctx.left = inputs
            ctx.save_for_backward(env, v)
            ctx.save_for_forward(env, v)

        @staticmethod
        def jvp(ctx: Any, de: Any, dv: Any, _: None) -> Any:
            env, v = ctx.saved_tensors
            return _hermitian(
                _transfer(de, v, v, ctx.left)
                + _transfer(env, dv, v, ctx.left)
                + _transfer(env, v, dv, ctx.left)
            )

        @staticmethod
        def backward(ctx: Any, grad: Any) -> tuple[Any, Any, None]:
            env, v = ctx.saved_tensors
            dl, _, dr = v.shape
            g = _hermitian(grad)
            # For sum_s A_s† E A_s, share U_s = A_s G between the
            # two derivatives. The right transfer exchanges the two legs.
            if ctx.left:
                a = v.reshape(dl, 2 * dr)
                u = (v.reshape(2 * dl, dr) @ g).reshape(dl, 2 * dr)
                de = u @ a.mH if ctx.needs_input_grad[0] else None
                dv = (env + env.mH) @ u if ctx.needs_input_grad[1] else None
            else:
                a = v.reshape(2 * dl, dr)
                u = (g @ v.reshape(dl, 2 * dr)).reshape(2 * dl, dr)
                de = a.mH @ u if ctx.needs_input_grad[0] else None
                dv = u @ (env + env.mH) if ctx.needs_input_grad[1] else None
            return de, dv.reshape_as(v) if dv is not None else None, None

    return Single.apply


def _use_single(env: Any, site: Any) -> bool:
    return bool(
        site.is_cuda
        and min(site.shape[0], site.shape[2]) >= 128
        and _torch().is_grad_enabled()
        and (site.requires_grad or env.requires_grad)
    )


def _step(env: Any, site: Any, left: bool) -> Any:
    v = _scaled(site)
    # Open ket/bra pairs need all four environments, including non-Hermitian
    # off-diagonal blocks. Do not project them onto the Hermitian subspace.
    if env.ndim == 2 and _use_single(env, v):
        return _scaled(_single_op()(env, v, left))
    return _scaled(_transfer(env, v, v, left))


def _left(env: Any, site: Any) -> Any:
    return _step(env, site, True)


def _right(env: Any, site: Any) -> Any:
    return _step(env, site, False)


def _sweep(env: Any, sites: list[Any], transfer: Callable[[Any, Any], Any], segment: int) -> Any:
    def block(x: Any, *tensors: Any) -> Any:
        for v in tensors:
            x = transfer(x, v)
        return x

    if (
        not segment
        or not sites
        or not _torch().is_grad_enabled()
        or not (env.requires_grad or any(v.requires_grad for v in sites))
    ):
        return block(env, *sites)
    # Non-reentrant replay supports autograd.grad. Transfers use no randomness.
    replay = import_module("torch.utils.checkpoint").checkpoint
    for i in range(0, len(sites), segment):
        env = replay(
            block, env, *sites[i : i + segment], use_reentrant=False, preserve_rng_state=False
        )
    return env


def reduced(
    tensors: Iterable[Any],
    sites: int | Iterable[int],
    *,
    validate: bool = True,
    checkpoint: bool | int = False,
) -> Any:
    """Return a normalized one- or two-site density. The first index is the low bit.

    Each tensor has shape (left, 2, right). No canonical form is required.
    The two sites may be arbitrarily far apart. Validation synchronizes once.
    Set checkpoint=True to recompute transfer segments during backward or
    supply a positive integer to choose the number of sites per segment.
    """
    t = _torch()
    chain, q = _chain(t, tensors, sites)
    if type(checkpoint) is bool:
        segment = max(1, isqrt(len(chain)) // 2) if checkpoint else 0
    elif type(checkpoint) is int and checkpoint > 0:
        segment = checkpoint
    else:
        raise ValueError("checkpoint must be a bool or a positive integer.")
    with t.autocast(chain[0].device.type, enabled=False):
        first, last = min(q), max(q)
        boundary = chain[0].new_ones((1, 1))
        left = _sweep(boundary, chain[:first], _left, segment)
        if first != last:
            # Keep the first physical pair as four independent environments.
            dl, _, dr = chain[first].shape
            a = _scaled(chain[first]).reshape(dl, 2 * dr)
            pair = a.mH @ (left @ a)
            left = _scaled(pair.reshape(2, dr, 2, dr).permute(2, 0, 1, 3).reshape(4, dr, dr))
            left = _sweep(left, chain[first + 1 : last], _left, segment)
        right = _sweep(boundary, chain[:last:-1], _right, segment)
        # Close the last physical site directly against the right environment.
        v = _scaled(chain[last])
        dl, _, dr = v.shape
        b = len(q)
        tmp = (left.reshape(-1, dl) @ v.reshape(dl, 2 * dr)).reshape(-1, dr) @ right
        tmp = tmp.reshape(b, b, dl, 2, dr)
        rho = tmp.permute(3, 0, 1, 2, 4).reshape(-1, dl * dr) @ v.conj().transpose(1, 2).reshape(
            dl * dr, 2
        )
        rho = rho.reshape(2, b, b, 2).transpose(2, 3).reshape(2 * b, 2 * b)
        if q[0] == last and len(q) == 2:
            rho = rho.reshape(2, 2, 2, 2).permute(1, 0, 3, 2).reshape(4, 4)
        rho = (rho + rho.mH) * 0.5
        norm = rho.real.diagonal().sum()
        if validate and not bool(t.isfinite(norm) & (norm > 0)):
            raise ValueError("Expected finite tensors with nonzero MPS norm.")
        return rho / norm


def local_witness2(
    tensors: Iterable[Any],
    sites: int | Iterable[int],
    *,
    validate: bool = True,
    checkpoint: bool | int = False,
) -> Any:
    """Differentiate a local order-two witness with optional segment replay as in reduced."""
    rho = reduced(tensors, sites, validate=validate, checkpoint=checkpoint)
    return witness2(rho, validate=False)


def apply_gate(
    tensors: Iterable[Any],
    gate: Any,
    sites: int | Iterable[int],
    *,
    max_bond: int | None = None,
    validate: bool = True,
) -> tuple[Any, ...]:
    """Apply one local gate without truncation. A pair must be adjacent.

    Return a new tuple sharing untouched tensors. For a pair with bond
    dimensions (dl,dm,dr), the new bond is min(2*dl, 4*dm, 2*dr). max_bond
    is a guard on this exact representation. It never triggers an SVD.
    """
    t = _torch()
    a, q = _chain(t, tensors, sites)
    _device(t, gate)
    if gate.device != a[0].device or gate.dtype != a[0].dtype:
        raise TypeError("Gate must match the state dtype and device.")
    if max_bond is not None and (type(max_bond) is not int or max_bond < 1):
        raise ValueError("max_bond must be a positive integer.")
    d = 1 << len(q)
    if gate.shape != (d, d):
        raise ValueError("Gate shape must match the sites.")
    if len(q) == 2 and abs(q[1] - q[0]) != 1:
        raise ValueError("A two-site MPS gate requires adjacent sites.")
    with t.autocast(gate.device.type, enabled=False):
        if validate:
            with t.no_grad():
                eye = t.eye(d, dtype=gate.dtype, device=gate.device)
                tol = 2e-5 if gate.real.dtype == t.float32 else 1e-10
                if not bool((gate.mH @ gate - eye).abs().amax() < tol):
                    raise ValueError("Expected a unitary gate.")
        i = min(q)
        v = a[i]
        dl, _, dm = v.shape
        if len(q) == 1:
            a[i] = gate @ v
            return tuple(a)
        w = a[i + 1]
        dr = w.shape[-1]
        k = min(2 * dl, 4 * dm, 2 * dr)
        if max_bond is not None and k > max_bond:
            raise ValueError(f"Exact gate would need bond {k}, exceeding max_bond={max_bond}.")
        g = gate.reshape(2, 2, 2, 2)
        if q[0] == i:
            g = g.permute(1, 0, 3, 2)
        if k == 4 * dm:
            # Open the left physical input and output as two binary virtual legs.
            delta = t.eye(2, dtype=v.dtype, device=v.device)
            lhs = v.transpose(1, 2)[:, None, :, :, None] * delta[None, :, None, None, :]
            rhs = g.permute(2, 0, 1, 3).reshape(8, 2) @ w
        else:
            pair = (v.reshape(2 * dl, dm) @ w.reshape(dm, 2 * dr)).reshape(dl, 4, dr)
            pair = g.reshape(4, 4) @ pair
            ident = t.eye(k, dtype=v.dtype, device=v.device)
            lhs, rhs = (ident, pair) if k == 2 * dl else (pair, ident)
        a[i], a[i + 1] = lhs.reshape(dl, 2, k), rhs.reshape(k, 2, dr)
        return tuple(a)
