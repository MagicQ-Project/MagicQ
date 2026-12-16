"""Differentiable two-site DMRG and real-time TDVP in complex double precision.

Use physical objectives such as energies, densities or local magic. The gauge
inside a retained Schmidt space and the phase of a ground vector are arbitrary.
The first-order pullbacks are defined on locally constant rank schedules.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from importlib import import_module
from math import isfinite
from operator import index
from typing import TYPE_CHECKING, Any

from .torch import _torch

if TYPE_CHECKING:
    from ._core import MPS, OperatorMPO


@dataclass(frozen=True)
class GroundState:
    """Differentiable state and energies after a fixed number of sweeps."""

    state: tuple[Any, ...]
    sweep_energies: tuple[Any, ...]
    largest_bond: int
    discarded_weight_sum: Any

    @property
    def energy(self) -> Any:
        """Final variational energy."""
        return self.sweep_energies[-1]


@dataclass(frozen=True)
class TimeEvolution:
    """Differentiable MPS and energy history, including the initial energy."""

    state: tuple[Any, ...]
    energies: tuple[Any, ...]
    largest_bond: int
    discarded_weight_sum: Any


def _scalar(value: Any, name: str, device: Any = None) -> Any:
    t = _torch()
    if not isinstance(value, t.Tensor):
        value = t.as_tensor(value, dtype=t.float64, device=device)
    if value.device.type not in ("cpu", "cuda") or (device is not None and device != value.device):
        raise ValueError("Use one CPU, CUDA or HIP device throughout the sweep.")
    if (
        value.ndim
        or value.is_complex()
        or not value.is_floating_point()
        or not bool(t.isfinite(value))
    ):
        raise ValueError(f"{name} must be a finite real scalar.")
    return value.to(dtype=t.float64)


def xxz(n: int, delta: Any = 1.0) -> tuple[Any, ...]:
    """Open spin-1/2 XXZ chain. A real scalar tensor delta chooses the device."""
    t = _torch()
    d = _scalar(delta, "delta")
    n = index(n)
    if n < 2:
        raise ValueError("Need at least two spins.")
    eye = t.eye(2, dtype=t.complex128, device=d.device)
    x = eye.flip(0)
    y = x * eye.new_tensor([[0, -1j], [1j, 0]])
    z = eye * eye.new_tensor([1, -1])
    zero = t.zeros_like(eye)
    first = t.stack((eye, x / 4, y / 4, z * (d / 4), zero), -1)
    last = t.stack((x, y, z, eye))
    bulk = t.cat((first.unsqueeze(0), last.unsqueeze(-1) * eye.new_tensor([0, 0, 0, 0, 1])))
    return (bulk[:1],) + (bulk,) * (n - 2) + (bulk[:, :, :, -1:],)


def _local(left: Any, right: Any) -> Any:
    """Build a small effective Hamiltonian in center-index order."""
    g, a, _ = left.shape
    b = right.shape[1]
    h = left.reshape(g, -1).T @ right.reshape(g, -1)
    return h.reshape(a, a, b, b).transpose(1, 2).reshape(a * b, a * b)


def _action(left: Any, right: Any, x: Any) -> Any:
    return ((left @ x) @ right.mT).sum(0)


@lru_cache(maxsize=1)
def _ops() -> tuple[Any, Any]:
    # Keep the optional PyTorch dependency lazy at package import.
    t = _torch()
    once_differentiable: Callable[[Callable[..., Any]], Callable[..., Any]] = (
        t.autograd.function.once_differentiable
    )

    class Basis(t.autograd.Function):  # type: ignore[misc, name-defined]
        """A horizontal lift of a retained left Schmidt space."""

        @staticmethod
        def forward(ctx: Any, x: Any, cap: int, cutoff: float) -> tuple[Any, Any]:
            u, s, vh = t.linalg.svd(x, full_matrices=False)
            # At a cut through a multiplet, lower the rank to the previous gap.
            # Keep the chart invariant under rotations within every multiplet.
            p = s.square()
            # One rank read per split. Keep the whole cluster at a cutoff
            # if the cap allows it. Otherwise drop the cluster as a unit.
            slots = t.arange(1, len(p) + 1, device=x.device)
            tail = p.flip(0).cumsum(0).flip(0)
            wanted = (tail > cutoff * tail[0]).sum()
            next_s = t.cat((s[1:], s.new_zeros(1)))
            valid = (slots <= cap) & (s > 1e-14 * s[0]) & (s > next_s * (1 + 1e-9))
            enough = valid & (slots >= wanted)
            best = t.where(enough, slots, len(s) + 1).amin()
            fallback = t.where(valid, slots, 0).amax()
            k = int(t.where(best <= len(s), best, fallback))
            if k < 1:
                raise ValueError(
                    "Zero center or unresolved leading Schmidt multiplet. Increase max_bond."
                )
            loss = p[k:].sum() / p.sum()
            ctx.mark_non_differentiable(loss)
            ctx.save_for_backward(u, s, vh)
            return u[:, :k], loss

        @staticmethod
        @once_differentiable
        def backward(ctx: Any, grad: Any, _: Any) -> tuple[Any, None, None]:
            u, s, vh = ctx.saved_tensors
            k = grad.shape[1]
            keep, drop = u[:, :k], u[:, k:]
            # Solve the cross-gap Sylvester equation in singular coordinates.
            # Rotations within the kept space cancel in gauge-invariant losses.
            if k == u.shape[0]:
                # A complete basis changes only by a unitary gauge.
                return t.zeros((k, vh.shape[-1]), dtype=u.dtype, device=u.device), None, None
            if k < len(s):
                cross = drop.mH @ grad
                gap = (s[:k] - s[k:, None]) * (s[:k] + s[k:, None])
                w = cross / gap
                dx = drop @ (w * s[:k]) @ vh[:k] + keep @ (w.mH * s[k:]) @ vh[k:]
            else:
                dx = 0
            if u.shape[0] > u.shape[1]:
                # Include the missing left-null complement without forming
                # its basis or dividing by a squared small singular value.
                dx = dx + ((grad - u @ (u.mH @ grad)) / s[:k]) @ vh[:k]
            return dx, None, None

    class Ground(t.autograd.Function):  # type: ignore[misc, name-defined]
        """Isolated eigenvector pullback, independent of the excited-state gauge."""

        @staticmethod
        def forward(ctx: Any, left: Any, right: Any, x: Any, limit: int, tol: float) -> Any:
            ctx.tol = tol
            if x.numel() <= limit:
                h = _local(left, right)
                if not t.allclose(h, h.mH, atol=1e-11, rtol=1e-10):
                    raise ValueError("Expected a Hermitian effective Hamiltonian.")
                e, u = t.linalg.eigh(h)
                if not bool(e[1] - e[0] > 1e-12 * (1 + e[0].abs())):
                    raise ArithmeticError("Degenerate local ground state. Select a gapped branch.")
                ctx.save_for_backward(left, right, e, u)
                return u[:, 0].reshape_as(x)
            v, energy = _lanczos(t, left, right, x, tol)
            ctx.save_for_backward(left, right, energy, v)
            return v

        @staticmethod
        @once_differentiable
        def backward(ctx: Any, grad: Any) -> tuple[Any, Any, None, None, None]:
            left, right, e, u = ctx.saved_tensors
            if e.ndim:
                v = u[:, 0].reshape_as(grad)
                z = (u[:, 1:] @ ((u[:, 1:].mH @ grad.flatten()) / (e[0] - e[1:]))).reshape_as(v)
            else:
                v = u
                z = _adjoint(t, left, right, e, v, grad, ctx.tol)
            # Contractions of the rank-one adjoint with the untouched block.
            # The variations are restricted to Hermitian MPO families.
            dl = (z @ right.conj()) @ v.mH
            dr = (z.T @ left.conj()) @ v.conj()
            return dl, dr, None, None, None

    return Basis.apply, Ground.apply


def _lanczos(t: Any, left: Any, right: Any, x: Any, tol: float) -> tuple[Any, Any]:
    """Restarted, fully reorthogonalized solve outside the recorded tape."""
    # A pure product seed can be an excited eigenvector invariant under
    # Krylov iteration. A reproducible perturbation gives other sectors
    # overlap without touching the caller's random stream.
    rng = t.Generator(device=x.device).manual_seed(19)
    v = x + (1e-4 / x.numel() ** 0.5) * t.randn(
        x.shape, dtype=x.dtype, device=x.device, generator=rng
    )
    v = v / t.linalg.vector_norm(v)
    n = min(x.numel(), 40)
    for _ in range(6):
        basis = t.empty((n, x.numel()), dtype=x.dtype, device=x.device)
        diag = []
        off = []
        for j in range(n):
            basis[j] = v.flatten()
            w = _action(left, right, v).flatten()
            alpha = t.vdot(basis[j], w)
            diag.append(alpha)
            q = basis[: j + 1]
            for _pass in range(2):
                w = w - (q @ w.conj()).conj() @ q
            beta = t.linalg.vector_norm(w)
            off.append(beta)
            v = (w / beta.clamp_min(1e-30)).reshape_as(x)
            if (j + 1) % 8 == 0 or j == n - 1:
                # One device synchronization per group of eight vectors.
                values = t.stack(diag)
                bad = (t.stack(off) < 1e-14 * (1 + values.abs())) | (
                    values.imag.abs() > 1e-10 * (1 + values.real.abs())
                )
                k = int(t.where(bad, t.arange(j + 1, device=x.device), j + 1).amin())
                if k <= j:
                    if bool(values[k].imag.abs() > 1e-10 * (1 + values[k].real.abs())):
                        raise ValueError("Expected a Hermitian effective Hamiltonian.")
                    break
        count = min(k + 1, n)
        q = basis[:count]
        h = t.diag(values[:count].real)
        if count > 1:
            tri = t.diag(t.stack(off[: count - 1]), 1)
            h = h + tri + tri.T
        vals, vec = t.linalg.eigh(h)
        v = (vec[:, 0].to(x.dtype) @ q).reshape_as(x)
        if bool(
            t.linalg.vector_norm(_action(left, right, v) - vals[0] * v) <= tol * (1 + vals[0].abs())
        ):
            return v, vals[0]
    raise ArithmeticError("Local Lanczos residual above tolerance. Increase dense_limit.")


def _adjoint(t: Any, left: Any, right: Any, e: Any, v: Any, grad: Any, tol: float) -> Any:
    """Solve the projected positive definite reduced-resolvent equation."""

    def orth(x: Any) -> Any:
        return x - v * t.vdot(v.flatten(), x.flatten())

    x = t.zeros_like(v)
    b = orth(-grad)
    p = b
    rr = t.vdot(b.flatten(), b.flatten()).real
    threshold = float(rr) * tol**2
    if threshold == 0:
        return x
    for _ in range(min(2 * v.numel(), 512)):
        a = orth(_action(left, right, p) - e * p)
        denom = t.vdot(p.flatten(), a.flatten()).real
        if not bool(denom > 0):
            raise ArithmeticError("Local adjoint is not positive definite. Increase dense_limit.")
        step = rr / denom
        x = x + step * p
        b = orth(b - step * a)
        new = t.vdot(b.flatten(), b.flatten()).real
        if float(new) <= threshold:
            return orth(x)
        p = b + (new / rr) * p
        rr = new
    raise ArithmeticError("Local adjoint failed to converge. Check the local spectral gap.")


def _propagate(left: Any, right: Any, x: Any, tau: Any, order: int) -> tuple[Any, Any]:
    """Apply a shifted matrix exponential using a fixed-order polynomial."""
    t = _torch()
    # Reuse a packed Hamiltonian for all polynomial terms. On small centers
    # two matrix products avoid launching a separate reduction per term.
    a, b = x.shape
    packed = x.numel() <= 2048 and max(a, b) <= 64
    if packed:
        lhs = left.transpose(0, 1).reshape(-1, a)
        rhs = right.mT.reshape(-1, b)

    def act(v: Any) -> Any:
        if packed:
            return (lhs @ v).reshape(a, -1) @ rhs
        return _action(left, right, v)

    first = act(x)
    value = t.vdot(x.flatten(), first.flatten())
    shift = value.real
    z = (-1j * tau) * (first - shift * x)
    out = x + z
    for j in range(2, order + 1):
        z = ((-1j * tau) / j) * (act(z) - shift * z)
        out = out + z
    return out * t.exp(-1j * tau * shift), t.linalg.vector_norm(z).detach()


def _project(env: Any, w: Any, left: bool) -> Any:
    b, d, _ = env.shape
    a = (w @ env.reshape(b, -1)).reshape(-1, 2, 2, d, d)
    a = a.permute(0, 3, 1, 4, 2) if left else a.permute(0, 1, 3, 2, 4)
    return a.reshape(-1, 2 * d, 2 * d)


def _advance(block: Any, site: Any, left: bool) -> Any:
    q = site.reshape(-1, site.shape[-1]) if left else site.reshape(site.shape[0], -1).T
    return q.mH @ (block @ q)


class _Chain:
    def __init__(self, h: Any, x: Any, cap: int, cutoff: float, dt: Any = None) -> None:
        # Keep native classes out of the globals retained by backward
        # callbacks when a script exits with a live autograd graph.
        from ._core import MPS, OperatorMPO

        t = _torch()
        self.cap = index(cap)
        self.cutoff = float(cutoff)
        if self.cap < 1 or not 0 <= self.cutoff < 1:
            raise ValueError("Choose max_bond >= 1 and 0 <= cutoff < 1.")
        w = list(h.tensors()) if isinstance(h, OperatorMPO) else list(h)
        a = list(x.tensors()) if isinstance(x, MPS) else list(x)
        if len(a) != len(w) or len(a) < 2:
            raise ValueError("Supply matching open chains of length >= 2.")
        self.n = len(a)
        devices = {v.device for v in w + a + [dt] if isinstance(v, t.Tensor)}
        if len(devices) > 1 or any(d.type not in ("cpu", "cuda") for d in devices):
            raise ValueError("Use one CPU, CUDA or HIP device.")
        self.device = next(iter(devices), t.device("cpu"))

        def convert(v: Any) -> Any:
            if isinstance(v, t.Tensor):
                return v.to(dtype=t.complex128)
            return t.tensor(v, dtype=t.complex128, device=self.device)

        self.a = [convert(v) for v in a]
        self.wl = []
        self.wr = []
        b = c = 1
        for tensor, site in zip(w, self.a):
            op = convert(tensor)
            if op.ndim == 3 and op.shape[1] == 4:
                op = op.reshape(op.shape[0], 2, 2, -1).transpose(1, 2)
            if op.ndim != 4 or op.shape[:3] != (b, 2, 2) or op.shape[-1] < 1:
                raise ValueError("Expected MPO axes (left,bra,ket,right) or (left,4,right).")
            if site.ndim != 3 or site.shape[:2] != (c, 2) or site.shape[-1] < 1:
                raise ValueError("Expected MPS axes (left,2,right).")
            self.wl.append(op.permute(3, 1, 2, 0).reshape(-1, b))
            b, c = op.shape[-1], site.shape[-1]
            self.wr.append(op.reshape(-1, b))
        if b != 1 or c != 1:
            raise ValueError("Expected open boundary bonds of one.")
        if not bool(t.stack([t.isfinite(v).all() for v in self.a + self.wl]).all()):
            raise ValueError("All tensors must be finite.")
        # Put the center on site zero using a subspace gauge, including for
        # linearly dependent representations returned by exact local gates.
        basis, _ = _ops()
        for i in range(self.n - 1, 0, -1):
            s = self.a[i]
            mat = s.reshape(s.shape[0], -1)
            v, _ = basis(mat.mH, min(mat.shape), 0.0)
            self.a[i] = v.mH.reshape(-1, 2, s.shape[-1])
            self.a[i - 1] = self.a[i - 1] @ (mat @ v)
        norm = t.linalg.vector_norm(self.a[0])
        if not bool(t.isfinite(norm) & (norm > 0)):
            raise ValueError("Expected a finite nonzero initial state.")
        self.a[0] = self.a[0] / norm
        self.largest = max(v.shape[2] for v in self.a)
        self.env = [self.a[0].new_ones((1, 1, 1))] * (self.n + 1)
        for i in range(self.n - 1, 0, -1):
            self.env[i] = _advance(_project(self.env[i + 1], self.wr[i], False), self.a[i], False)
        self.loss = norm.new_zeros(())

    def energy(self) -> Any:
        e = _advance(_project(self.env[1], self.wr[0], False), self.a[0], False).squeeze()
        if not bool(_torch().isfinite(e) & (e.imag.abs() < 1e-9 * (1 + e.real.abs()))):
            raise ValueError("Expected a finite Hermitian energy.")
        return e.real

    def sweep(self, optimize: Any, evolve: bool) -> None:
        t = _torch()
        a, env = self.a, self.env
        basis, _ = _ops()
        for forward in (True, False):
            for i in range(self.n - 1) if forward else range(self.n - 2, -1, -1):
                left = _project(env[i], self.wl[i], True)
                right = _project(env[i + 2], self.wr[i + 1], False)
                dl, _, bond = a[i].shape
                dr = a[i + 1].shape[-1]
                x = a[i].reshape(-1, bond) @ a[i + 1].reshape(bond, -1)
                y = optimize(left, right, x, False)
                u, discard = basis(y if forward else y.mH, self.cap, self.cutoff)
                k = u.shape[-1]
                self.largest = max(self.largest, k)
                self.loss = self.loss + discard
                center = u.mH @ y if forward else y @ u
                center = center / t.linalg.vector_norm(center)
                a[i] = (u if forward else center).reshape(dl, 2, k)
                a[i + 1] = (center if forward else u.mH).reshape(k, 2, dr)
                if forward:
                    env[i + 1] = _advance(left, a[i], True)
                    if evolve and i + 2 < self.n:
                        a[i + 1] = optimize(
                            env[i + 1], right, a[i + 1].reshape(k, -1), True
                        ).reshape(k, 2, dr)
                else:
                    env[i + 1] = _advance(right, a[i + 1], False)
                    if evolve and i:
                        a[i] = optimize(left, env[i + 1], a[i].reshape(-1, k), True).reshape(
                            dl, 2, k
                        )


def dmrg(
    hamiltonian: OperatorMPO | Sequence[Any],
    initial: MPS | Sequence[Any],
    *,
    sweeps: int = 3,
    max_bond: int = 16,
    cutoff: float = 1e-14,
    dense_limit: int = 256,
    tolerance: float = 1e-11,
) -> GroundState:
    """Run fixed two-site sweeps. Differentiate isolated local ground vectors.

    Use a trainable MPO sequence for Hamiltonian gradients. The initial state
    selects a basin. A gap is required at each solve and across every retained
    Schmidt cut. The local eigensolver uses Lanczos above dense_limit.
    """
    chain = _Chain(hamiltonian, initial, max_bond, cutoff)
    if (
        index(sweeps) < 1
        or index(dense_limit) < 1
        or not isfinite(tolerance)
        or not 0 < tolerance < 1
    ):
        raise ValueError("Invalid sweep count, dense limit or tolerance.")
    _, ground = _ops()

    def optimize(left: Any, right: Any, x: Any, reverse: bool) -> Any:
        return ground(left, right, x, dense_limit, tolerance)

    energies = []
    for _ in range(sweeps):
        chain.sweep(optimize, False)
        energies.append(chain.energy())
    return GroundState(tuple(chain.a), tuple(energies), chain.largest, chain.loss)


def tdvp(
    hamiltonian: OperatorMPO | Sequence[Any],
    initial: MPS | Sequence[Any],
    dt: Any,
    steps: int,
    *,
    max_bond: int = 16,
    cutoff: float = 1e-14,
    order: int = 14,
    checkpoint: bool = False,
) -> TimeEvolution:
    """Symmetric two-site projector splitting with trainable time and MPO.

    Each local exponential uses a centered Taylor polynomial. A large last
    term raises an error. checkpoint=True recomputes polynomial intermediates
    during backward to save memory.
    """
    t = _torch()
    if index(steps) < 1 or not 4 <= index(order) <= 64:
        raise ValueError("Choose steps >= 1 and 4 <= order <= 64.")
    chain = _Chain(hamiltonian, initial, max_bond, cutoff, dt)
    half = _scalar(dt, "dt", chain.device) / 2
    errors = []

    def optimize(left: Any, right: Any, x: Any, reverse: bool) -> Any:
        tau = -half if reverse else half
        if checkpoint and t.is_grad_enabled():
            recompute = import_module("torch.utils.checkpoint").checkpoint

            out, err = recompute(_propagate, left, right, x, tau, order, use_reentrant=False)
        else:
            out, err = _propagate(left, right, x, tau, order)
        errors.append(err)
        return out

    energies = [chain.energy()]
    for _ in range(steps):
        chain.sweep(optimize, True)
        energies.append(chain.energy())
    if not bool(t.stack(errors).amax() < 1e-11):
        raise ArithmeticError("Large TDVP polynomial tail. Decrease dt or increase order.")
    return TimeEvolution(tuple(chain.a), tuple(energies), chain.largest, chain.loss)
