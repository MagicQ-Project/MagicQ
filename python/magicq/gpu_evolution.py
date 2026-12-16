"""Double-precision GPU evolution via CuPy. HIP support is experimental.

Site zero is the least significant bit in dense arrays and the first site
in an MPS. The GPU state stays on the current device and stream. Use one
device and stream for the lifetime of a state. Adaptive MPS truncation
synchronizes small vectors of singular values. Dense noisy evolution
does not expand any local gate into a global matrix.
"""

from __future__ import annotations

from importlib import import_module
from operator import index
from typing import Any, TYPE_CHECKING
from collections.abc import Iterable

if TYPE_CHECKING:
    from ._core import Circuit, MPS

import numpy as np


def _xp() -> Any:
    try:
        cp = import_module("cupy")
    except ImportError as exc:
        raise ImportError("Install CuPy matching your GPU runtime to use GPU evolution.") from exc
    return cp


def _host(a: Any) -> np.ndarray[Any, Any]:
    return a.get() if hasattr(a, "get") else np.asarray(a)


def _truncation(max_bond: int, cutoff: float) -> tuple[int, float]:
    cap = index(max_bond)
    if cap < 0 or not 0 <= cutoff < 1:
        raise ValueError("Use max_bond >= 0 (0 is uncapped) and 0 <= cutoff < 1.")
    return cap, float(cutoff)


def _split_count(s: Any, cap: int, cutoff: float) -> tuple[int, float, float]:
    """Match the C++ discarded-weight rule, including normalization after a hard cap."""
    sq = _host(s) ** 2
    total = sq.sum()
    if not np.isfinite(total) or total <= 0:
        raise ArithmeticError("SVD returned an invalid total Schmidt weight.")
    drop = np.cumsum(sq[::-1])
    k = max(1, len(sq) - int(drop.searchsorted(cutoff * total, side="right")))
    if cap:
        k = min(k, cap)
    return k, float(np.sqrt(sq[:k].sum())), float(sq[k:].sum() / total)


def _xxz(time: float, delta: float, exchange: float) -> np.ndarray[Any, Any]:
    t = time * exchange / 2
    phase = np.exp(0.5j * t * delta)
    stay, swap = phase * np.cos(t), -1j * phase * np.sin(t)
    return np.array(
        [
            [phase.conjugate(), 0, 0, 0],
            [0, stay, swap, 0],
            [0, swap, stay, 0],
            [0, 0, 0, phase.conjugate()],
        ]
    )


class GpuMPS:
    """Open qubit MPS with a moving orthogonality center.

    Construct from normalized site tensors of shape (left, 2, right), e.g.
    ``GpuMPS(cpu_mps.tensors())``. The input is copied. Evolution methods
    update this object in place and return it for chaining. The running
    discarded_weight_sum is a sum of local losses, not a global error bound.
    """

    def __init__(self, tensors: Iterable[Any]) -> None:
        cp = _xp()
        sites = [cp.array(a, dtype=cp.complex128, order="C", copy=True) for a in tensors]
        bond = 1
        for q, t in enumerate(sites):
            if t.ndim != 3 or t.shape[:2] != (bond, 2) or t.shape[2] < 1:
                raise ValueError(f"Site {q} must have shape ({bond}, 2, right), right >= 1.")
            bond = t.shape[2]
        if bond != 1 or not sites:
            raise ValueError("Expected a nonempty open chain with last bond 1.")
        self._sites = sites
        self._center = len(sites) - 1
        self.largest_bond = max(t.shape[2] for t in sites)
        self.discarded_weight_sum = 0.0
        self._move(0, 0)
        if not abs(float(cp.linalg.norm(sites[0])) - 1) < 1e-9:
            raise ValueError("The MPS must be normalized.")

    @classmethod
    def product(cls, bits: str) -> GpuMPS:
        """Build a binary product state. The leftmost digit specifies site zero."""
        if not isinstance(bits, str) or not bits or set(bits) - {"0", "1"}:
            raise ValueError("Use a nonempty string of binary digits.")
        # Product tensors are already isometric. No QR sweep or per-site upload.
        state = cls.__new__(cls)
        basis = _xp().eye(2, dtype=np.complex128).reshape(2, 1, 2, 1)
        state._sites = [basis[int(b)] for b in bits]
        state._center = 0
        state.largest_bond = 1
        state.discarded_weight_sum = 0.0
        return state

    def to_cpu(self) -> MPS:
        """Transfer site tensors into an independent MagicQ MPS, without dense expansion."""
        from magicq import MPS

        return MPS([np.ascontiguousarray(_host(t)) for t in self._sites])

    def _move(self, lo: int, hi: int) -> None:
        cp = _xp()
        a = self._sites
        while self._center > hi:
            i = self._center
            left, _, right = a[i].shape
            # Transposed QR gives a right-isometric site even for complex tensors.
            q, r = cp.linalg.qr(a[i].reshape(left, 2 * right).T, mode="reduced")
            a[i - 1], a[i] = a[i - 1] @ r.T, q.T.reshape(-1, 2, right)
            self._center -= 1
        while self._center < lo:
            i = self._center
            left, _, right = a[i].shape
            q, r = cp.linalg.qr(a[i].reshape(2 * left, right), mode="reduced")
            nxt = (r @ a[i + 1].reshape(right, -1)).reshape(r.shape[0], 2, -1)
            a[i], a[i + 1] = q.reshape(left, 2, -1), nxt
            self._center += 1

    def _apply(self, i: int, u: Any, cap: int, cutoff: float) -> None:
        cp = _xp()
        self._move(i, i + 1)
        a, b = self._sites[i : i + 2]
        left, _, mid = a.shape
        right = b.shape[2]
        theta = (a.reshape(-1, mid) @ b.reshape(mid, -1)).reshape(left, 4, right)
        matrix = (u @ theta).reshape(2 * left, 2 * right)
        x, s, yh = cp.linalg.svd(matrix, full_matrices=False)
        k, norm, loss = _split_count(s, cap, cutoff)
        lhs = cp.ascontiguousarray(x[:, :k]).reshape(left, 2, k)
        rhs = (yh[:k] * (s[:k, None] / norm)).reshape(k, 2, right)
        self._sites[i : i + 2] = [lhs, rhs]
        self._center = i + 1
        self.largest_bond = max(self.largest_bond, k)
        self.discarded_weight_sum += loss

    def apply_pair(
        self, site: int, gate: Any, *, max_bond: int = 64, cutoff: float = 1e-12
    ) -> GpuMPS:
        """Apply a 4 by 4 unitary to (site, site+1), with site the low bit."""
        i = index(site)
        if not 0 <= i < len(self._sites) - 1:
            raise ValueError("The pair must lie inside the chain.")
        u = np.asarray(_host(gate), dtype=np.complex128)
        if u.shape != (4, 4) or not np.allclose(u.conj().T @ u, np.eye(4), atol=1e-10, rtol=0):
            raise ValueError("Expected a unitary gate of shape (4, 4).")
        # The contraction flattens a pair in C order (first site high bit).
        perm = [0, 2, 1, 3]
        self._apply(i, _xp().asarray(u[perm][:, perm]), *_truncation(max_bond, cutoff))
        return self

    def tebd_xxz(
        self,
        dt: float,
        steps: int,
        delta: float = 1.0,
        exchange: float = 1.0,
        *,
        max_bond: int = 64,
        cutoff: float = 1e-12,
    ) -> GpuMPS:
        """Advance the open XXZ chain using even-half, odd-full, even-half layers.

        Gate and truncation order follow magicq.xxz_step. Adjacent half steps
        are kept separate because truncation makes their combination inequivalent.
        """
        cap, cutoff = _truncation(max_bond, cutoff)
        steps = index(steps)
        if steps < 1 or not np.isfinite([dt * steps, dt * exchange, dt * exchange * delta]).all():
            raise ValueError("Provide positive steps and finite XXZ parameters.")
        # XXZ is symmetric under exchange of the physical indices.
        half, full = _xp().asarray(
            np.stack([_xxz(dt / 2, delta, exchange), _xxz(dt, delta, exchange)])
        )
        for _ in range(steps):
            for parity, gate in ((0, half), (1, full), (0, half)):
                for i in range(parity, len(self._sites) - 1, 2):
                    self._apply(i, gate, cap, cutoff)
        return self

    def reduced(self, keep: Iterable[int], *, max_bytes: int = 512 << 20) -> Any:
        """Return a CuPy density matrix. keep[0] is the least significant output bit.

        Contracts only the requested span. max_bytes bounds the largest single
        planned contraction array, excluding the input and QR workspace.
        """
        cp = _xp()
        keep = [index(q) for q in keep]
        if len(set(keep)) != len(keep) or any(q < 0 or q >= len(self._sites) for q in keep):
            raise ValueError("Choose distinct sites inside the chain.")
        if not keep:
            return cp.ones((1, 1), dtype=cp.complex128)
        selected = sorted(keep)
        lo, hi = selected[0], selected[-1]
        size = 1 << len(keep)
        contiguous = hi - lo + 1 == len(keep)
        peak = size * size
        if contiguous:
            peak = max(
                peak,
                size * self._sites[lo].shape[0] * max(t.shape[2] for t in self._sites[lo : hi + 1]),
            )
        else:
            rank = max(max(t.shape) for t in self._sites[lo : hi + 1])
            peak *= rank * rank
        if peak * 16 > index(max_bytes):
            raise MemoryError("Reduce the requested subsystem or increase max_bytes.")
        # Shift the center on a shallow list copy. QR replaces, never mutates, tensors.
        tmp = type(self).__new__(type(self))
        tmp._sites, tmp._center = self._sites.copy(), self._center
        tmp._move(lo, hi)
        sites = tmp._sites
        if contiguous:
            block = sites[lo]
            for q in range(lo + 1, hi + 1):
                a = sites[q]
                block = block.reshape(-1, a.shape[0]) @ a.reshape(a.shape[0], -1)
            block = block.reshape(sites[lo].shape[0], size, -1).transpose(1, 0, 2)
            block = block.reshape(size, -1)
            rho = block @ block.conj().T
        else:
            env = cp.eye(sites[lo].shape[0], dtype=cp.complex128)[None, None]
            for q in range(lo, hi + 1):
                a = sites[q]
                if q in selected:
                    # Keep both physical legs open. fuse with prior ket/bra indices.
                    a = a.reshape(a.shape[0], -1)
                    env = a.T @ env @ a.conj()
                    d, _, r, _ = env.shape
                    env = env.reshape(d, d, 2, r // 2, 2, r // 2).transpose(0, 2, 1, 4, 3, 5)
                    env = env.reshape(d * 2, d * 2, r // 2, r // 2)
                else:
                    x, y = a[:, 0, :], a[:, 1, :]
                    env = x.T @ env @ x.conj() + y.T @ env @ y.conj()
            rho = env.trace(axis1=-2, axis2=-1)
        axes = [selected.index(i) for i in reversed(keep)]
        rho = rho.reshape([2] * (2 * len(keep))).transpose(axes + [i + len(keep) for i in axes])
        return cp.ascontiguousarray(rho.reshape(size, size))


# A thread owns the entire local ket/bra block, so it can scatter the
# transformed entries in place without atomics or a global transpose.
# The register tile is at most 4x4 complex doubles. All lanes of a warp
# load the same small gate, and consecutive lanes follow compact columns.
_GATE = r"""
__device__ __forceinline__ double2 madd(double2 a, double2 b, double2 c) {
    c.x += a.x*b.x - a.y*b.y;
    c.y += a.x*b.y + a.y*b.x;
    return c;
}
__device__ __forceinline__ unsigned long long insert_bit(unsigned long long i,
                                                          unsigned long long mask) {
    return i + (i & ~(mask-1));
}
extern "C" __global__
void rotate(double2 *rho, const double2 *u, int n, int first, int second,
            unsigned long long total) {
    const unsigned long long t = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= total) return;
    const unsigned long long f = 1ull << first, s = 1ull << second;
    const unsigned long long d = 1ull << n;
    const unsigned long long mask = d/K - 1;
    const unsigned long long batch = t >> (2*(n-M));
    unsigned long long r = (t >> (n-M)) & mask, c = t & mask;
#if M == 1
    r = insert_bit(r, f);
    c = insert_bit(c, f);
#else
    const unsigned long long lo = f < s ? f : s, hi = f < s ? s : f;
    r = insert_bit(insert_bit(r, lo), hi);
    c = insert_bit(insert_bit(c, lo), hi);
#endif
    double2 *base = rho + (batch*d + r)*d + c;
    unsigned long long idx[K];
    #pragma unroll
    for (int i=0; i<K; ++i) idx[i] = ((i&1) ? f : 0) + ((i&2) ? s : 0);
    double2 block[K][K];
    #pragma unroll
    for (int col=0; col<K; ++col) {
        double2 x[K];
        #pragma unroll
        for (int i=0; i<K; ++i) x[i] = base[idx[i]*d + idx[col]];
        #pragma unroll
        for (int i=0; i<K; ++i) {
            double2 y = make_double2(0., 0.);
            #pragma unroll
            for (int j=0; j<K; ++j) y = madd(u[i*K+j], x[j], y);
            block[i][col] = y;
        }
    }
    #pragma unroll
    for (int row=0; row<K; ++row) {
        #pragma unroll
        for (int col=0; col<K; ++col) {
            double2 y = make_double2(0., 0.);
            #pragma unroll
            for (int j=0; j<K; ++j) {
                double2 z = u[col*K+j];
                z.y = -z.y;
                y = madd(z, block[row][j], y);
            }
            base[idx[row]*d + idx[col]] = y;
        }
    }
}
"""


# Partition matrix entries by h = row XOR col. In a depolarized site
# off-diagonal terms shrink by 1-p. Diagonal terms mix two rows with the
# same h, so groups of up to six channels can reuse one shared-memory tile.
# Lanes vary h, giving a permutation of consecutive global columns per warp.
_GROUPED = r"""
extern "C" __global__
void grouped(double2 *rho, const double *p, int n, int q, int count) {
    extern __shared__ double2 tile[];
    const int x = threadIdx.x, y = threadIdx.y;
    const int d = 1 << n;
    const int rows = 1 << count;
    const int h = (blockIdx.x & ((d >> 5) - 1)) * 32 + x;
    const int split = blockIdx.x >> (n - 5);
    const int batch = split >> (n - count);
    const int chunk = split & ((d >> count) - 1);
    const int base = (chunk & ((1 << q) - 1)) | ((chunk >> q) << (q + count));
    const double noise = p[batch];
    const unsigned long long offset = (unsigned long long)batch * d * d;
    for (int row=y; row<rows; row+=8) {
        int i = base + (row << q);
        tile[row*32+x] = rho[offset + (unsigned long long)i*d + (i^h)];
    }
    double scale = 1.;
    for (int k=0; k<count; ++k) {
        __syncthreads();
        const int stride = 1 << k;
        const bool off = (h >> (q+k)) & 1;
        const double w = off ? 0. : 0.5*noise;
        if (off) scale *= 1.-noise;
        for (int pair=y; pair<(rows >> 1); pair+=8) {
            int a = (pair + (pair & ~(stride-1)))*32 + x;
            int b = a + stride*32;
            double2 u = tile[a], v = tile[b];
            const double dx = w*(v.x-u.x), dy = w*(v.y-u.y);
            tile[a] = make_double2(u.x+dx, u.y+dy);
            tile[b] = make_double2(v.x-dx, v.y-dy);
        }
    }
    __syncthreads();
    for (int row=y; row<rows; row+=8) {
        int i = base + (row << q);
        double2 v = tile[row*32+x];
        rho[offset + (unsigned long long)i*d + (i^h)] = make_double2(v.x*scale, v.y*scale);
    }
}
"""


# One CUDA thread per local two-by-two block. Each complex element is read and
# written once. No full matrix scratch space or atomics for the channel.
_DEPOL = r"""
extern "C" __global__
void depolarize(double2 *rho, const double *p, int n, int q, unsigned long long total) {
    unsigned long long t = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= total) return;
    const unsigned long long b = t >> (2*n - 2);
    const double noise = p[b];
    const unsigned long long d = 1ull << n;
    const unsigned long long mask = (d >> 1) - 1, flag = 1ull << q;
    const unsigned long long r = (t >> (n - 1)) & mask, c = t & mask;
    // Insert a zero at bit q of the compact row and column indices.
    const unsigned long long i = r + (r & ~(flag - 1));
    const unsigned long long j = c + (c & ~(flag - 1));
    const unsigned long long base = (b*d + i)*d + j;
    const unsigned long long a = base + flag, z = base + flag*d;
    const double2 x = rho[base], y = rho[z+flag], u = rho[a], v = rho[z];
    const double dx = 0.5*noise*(y.x-x.x), dy = 0.5*noise*(y.y-x.y);
    rho[base] = make_double2(x.x+dx, x.y+dy);
    rho[z+flag] = make_double2(y.x-dx, y.y-dy);
    rho[a] = make_double2((1.-noise)*u.x, (1.-noise)*u.y);
    rho[z] = make_double2((1.-noise)*v.x, (1.-noise)*v.y);
}
"""


def _channel_array(rho: Any, p: Any, n: int, q: int) -> None:
    # Portable tensor expression for testing and comparison with the CUDA kernel.
    k = 1 << q
    hi = 1 << (n - q - 1)
    r = rho.reshape(-1, hi, 2, k, hi, 2, k)
    tr = r[:, :, 0, :, :, 0, :] + r[:, :, 1, :, :, 1, :]
    correction = tr * (p / 2).reshape(-1, 1, 1, 1, 1)
    r *= (1 - p).reshape(-1, 1, 1, 1, 1, 1, 1)
    r[:, :, 0, :, :, 0, :] += correction
    r[:, :, 1, :, :, 1, :] += correction


def _rotate(rho: Any, u: Any, sites: list[int], n: int, cp: Any) -> Any:
    """Apply U then U* to ket and bra indices. No global operator is built."""
    shape = rho.shape
    x = rho.reshape((shape[0],) + (2,) * (2 * n))
    dims = tuple(range(-len(sites), 0))
    for end, g in ((n, u), (2 * n, u.conj())):
        axes = tuple(end - q for q in reversed(sites))
        tmp = cp.moveaxis(x, axes, dims)
        x = (tmp.reshape(-1, len(g)) @ g.T).reshape(tmp.shape)
        x = cp.moveaxis(x, dims, axes)
    return cp.ascontiguousarray(x.reshape(shape))


def noisy_layers(
    rho: Any,
    layers: Iterable[Circuit],
    p: Any,
    *,
    validate: bool = True,
    max_bytes: int = 512 << 20,
) -> Any:
    """Evolve one dense input through layers of MagicQ circuits and local noise.

    Each layer is a magicq.Circuit followed by independent depolarization of
    *every* qubit with probability p. Supply a scalar or a 1-D array of noise
    strengths to sweep independent experiments in parallel. The return shape
    is (d,d) or (len(p),d,d) respectively, always CuPy complex128.

    rho may be a pure vector or a density matrix. Its shape is always checked.
    validate=False skips physical checks (including the expensive PSD test)
    for trusted states only. max_bytes limits the output payload. Budget extra
    space for gate intermediates and the optional eigensolver workspace.
    """
    return _noisy_layers(rho, layers, p, validate, max_bytes, use_kernel=True)


def _noisy_layers(
    rho: Any, layers: Iterable[Circuit], p: Any, validate: bool, max_bytes: int, *, use_kernel: bool
) -> Any:
    from magicq import Circuit

    cp = _xp()
    values = np.asarray(_host(p))
    if values.ndim > 1 or not values.size or values.dtype.kind not in "iuf":
        raise ValueError("p must be a real scalar or a nonempty vector of probabilities.")
    if not np.all((0 <= values) & (values <= 1)):
        raise ValueError("Noise probabilities must be in [0,1].")
    raw = cp.asarray(rho, dtype=cp.complex128)
    d = raw.shape[0] if raw.ndim else 0
    if d < 2 or d & (d - 1) or raw.shape not in ((d,), (d, d)):
        raise ValueError("rho must have shape (2**n,) or (2**n, 2**n), with n >= 1.")
    if 16 * values.size * d * d > index(max_bytes):
        raise MemoryError("Reduce the batch of probabilities or increase max_bytes.")
    if raw.ndim == 1:
        if validate and not abs(float(cp.linalg.norm(raw)) - 1) < 1e-10:
            raise ValueError("The state vector must have unit norm.")
        raw = cp.outer(raw, raw.conj())
    elif validate:
        if not (
            bool(cp.allclose(raw, raw.conj().T, atol=1e-10, rtol=0))
            and float(abs(cp.trace(raw) - 1)) < 1e-10
            and float(cp.linalg.eigvalsh(raw).min()) >= -1e-10
        ):
            raise ValueError("Expected a Hermitian positive semidefinite matrix of trace one.")
    n = d.bit_length() - 1
    probs = cp.asarray(np.ascontiguousarray(values, dtype=np.float64))
    out = cp.broadcast_to(raw, (values.size, d, d)).copy(order="C")
    # HIP uses the same batched contraction path without NVIDIA intrinsics.
    use_kernel = use_kernel and cp is not np and not cp.cuda.runtime.is_hip
    kernel = cp.RawKernel(_DEPOL, "depolarize") if cp is not np and use_kernel else None
    grouped = cp.RawKernel(_GROUPED, "grouped") if kernel is not None and n >= 5 else None
    total = out.size // 4
    gates = {}
    rotations = {}
    args: tuple[Any, ...]
    for layer in layers:
        if not isinstance(layer, Circuit):
            raise TypeError("Each layer must be a magicq.Circuit.")
        if layer.qubits() != n:
            raise ValueError("Circuit and input must use the same number of qubits.")
        for gate in layer.gates():
            u = gate.matrix()
            key = u.tobytes()
            if key not in gates:
                gates[key] = cp.asarray(u, dtype=cp.complex128, order="C")
            sites = gate.sites()
            if kernel is None:
                out = _rotate(out, gates[key], sites, n, cp)
            else:
                m = len(sites)
                if m not in rotations:
                    constants = f"#define K {1 << m}\n#define M {m}\n"
                    rotations[m] = cp.RawKernel(constants + _GATE, "rotate")
                jobs = out.size >> (2 * m)
                args = (
                    out,
                    gates[key],
                    np.int32(n),
                    np.int32(sites[0]),
                    np.int32(sites[-1]),
                    np.uint64(jobs),
                )
                rotations[m](((jobs + 127) // 128,), (128,), args)
        if grouped is not None:
            groups = (n + 5) // 6
            for group in range(groups):
                start = (group * n) // groups
                count = ((group + 1) * n) // groups - start
                blocks = out.size >> (5 + count)
                args = (out, probs, np.int32(n), np.int32(start), np.int32(count))
                grouped((blocks,), (32, 8), args, shared_mem=512 << count)
            continue
        for q in range(n):
            if kernel is None:
                _channel_array(out, probs, n, q)
            else:
                args = (out, probs, np.int32(n), np.int32(q), np.uint64(total))
                kernel(((total + 255) // 256,), (256,), args)
    return out if values.ndim else out[0]
