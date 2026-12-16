"""Two-site DMRG and projector-splitting TDVP for Hermitian qubit MPOs.

Use backend="numpy" explicitly to check the algorithms without CuPy. The
default uses CUDA with host-side control of small Krylov projections and
adaptive Schmidt ranks. Set backend="rocm" with HIP CuPy on AMD GPUs.
No full-chain state or Hamiltonian is formed.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from importlib import import_module
from math import isfinite
from operator import index
from typing import Any

import numpy as np

from ._core import MPS, OperatorMPO
from ._pair import PairAction, PairPlan, compile_pair
from ._transfer import compile_transfer, advance
from .gpu_evolution import GpuMPS, _host, _split_count, _truncation, _xp


@dataclass(frozen=True)
class GroundState:
    """Last sweep diagnostics. Convergence checks energy change and local residuals."""

    state: GpuMPS | MPS
    sweep_energies: list[float]
    max_local_residual: float
    last_discarded_weight_sum: float
    sweep_converged: bool
    largest_bond: int


@dataclass(frozen=True)
class TimeEvolution:
    """Times and energies include the input state at t = 0."""

    state: GpuMPS | MPS
    times: list[float]
    energies: list[float]
    discarded_weight_sum: float
    largest_bond: int


def _real_gauge(weights: list[np.ndarray[Any, Any]]) -> list[np.ndarray[Any, Any]] | None:
    """Seek a real MPO by cancelling opposite phases on each virtual leg."""
    phase = np.ones(1)
    result = []
    for w in weights:
        t = phase[:, None, None] * w
        # An outgoing column may be entirely real or entirely imaginary.
        # Pull its phase to the next site. Never round small entries to zero.
        imaginary = t.imag.any(axis=(0, 1))
        if np.any(imaginary & t.real.any(axis=(0, 1))):
            return None
        phase = np.where(imaginary, 1j, 1.0)
        result.append(np.where(imaginary, t.imag, t.real))
    return result if phase[0] == 1 else None


def _project(env: Any, weights: Any, left: bool) -> Any:
    """Attach one MPO tensor to a block, retaining the physical indices."""
    channels, d, _ = env.shape
    x = (weights @ env.reshape(channels, -1)).reshape(-1, 2, 2, d, d)
    # Each matrix indexes (virtual, physical) on the left or the reverse
    # on the right, matching a C-contiguous two-site center.
    x = x.transpose(0, 3, 1, 4, 2) if left else x.transpose(0, 1, 3, 2, 4)
    return x.reshape(-1, 2 * d, 2 * d)


def _advance(projected: Any, site: Any, left: bool) -> Any:
    block = site.reshape(-1, site.shape[2]) if left else site.reshape(site.shape[0], -1).T
    return block.conj().T @ (projected @ block)


# Keep the factorized Hamiltonian in library GEMM. Fuse the two CGS passes
# into five launches without materializing conjugates or host scalar reads.
# Each block uses 128 threads. All reductions are deterministic and FP64.
_REORTH = r"""
// Both implementations store the small recurrence as complex128. For real
// vectors the compiler can remove all imaginary terms in the inner products.
#ifdef MQ_REAL
using Scalar = double;
__device__ __forceinline__ double2 load(Scalar v) {return make_double2(v,0.);}
__device__ __forceinline__ Scalar store(double2 v) {return v.x;}
#else
using Scalar = double2;
__device__ __forceinline__ double2 load(Scalar v) {return v;}
__device__ __forceinline__ Scalar store(double2 v) {return v;}
#endif
__device__ __forceinline__ double2 warp_sum(double2 x) {
    for (int s = 16; s; s >>= 1) {
        x.x += __shfl_down_sync(0xffffffff, x.x, s);
        x.y += __shfl_down_sync(0xffffffff, x.y, s);
    }
    return x;
}

__device__ __forceinline__ double2 block_sum(double2 x) {
    __shared__ double2 sums[4];
    x = warp_sum(x);
    if (threadIdx.x % 32 == 0) sums[threadIdx.x / 32] = x;
    __syncthreads();
    x = threadIdx.x < 4 ? sums[threadIdx.x] : make_double2(0., 0.);
    if (threadIdx.x < 32) x = warp_sum(x);
    return x;
}

extern "C" __global__ void mq_project(const Scalar* q, const Scalar* z,
        double2* coeff, double2* ab, long long n, int k, int pass) {
    const int j = blockIdx.x;
    double2 sum = make_double2(0, 0);
    for (long long i = threadIdx.x; i < n; i += blockDim.x) {
        const double2 a = load(q[j*n + i]);
        const double2 b = load(z[i]);
        sum.x += a.x*b.x + a.y*b.y;
        sum.y += a.x*b.y - a.y*b.x;
    }
    sum = block_sum(sum);
    if (threadIdx.x == 0) {
        coeff[j] = sum;
        if (pass == 0 && j == k-1) ab[2*j] = sum;
    }
}

extern "C" __global__ void mq_remove_projection(const Scalar* q, Scalar* z,
        const double2* coeff, double* partial, long long n, int k, int pass) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    double norm2 = 0.;
    if (i < n) {
        double2 b = load(z[i]);
        double2 sum = make_double2(0., 0.);
        for (int j = 0; j < k; ++j) {
            const double2 a = load(q[j*n+i]);
            const double2 c = coeff[j];
            sum.x += a.x*c.x - a.y*c.y;
            sum.y += a.x*c.y + a.y*c.x;
        }
        b.x -= sum.x;
        b.y -= sum.y;
        z[i] = store(b);
        norm2 = b.x*b.x + b.y*b.y;
    }
    if (pass == 1) {
        const double2 total = block_sum(make_double2(norm2, 0.));
        if (threadIdx.x == 0) partial[blockIdx.x] = total.x;
    }
}

extern "C" __global__ void mq_normalize(Scalar* q, const Scalar* z,
        const double* partial, double2* ab, long long n, int k, int count) {
    __shared__ double beta;
    double norm2 = 0;
    for (int p = threadIdx.x; p < gridDim.x; p += blockDim.x) norm2 += partial[p];
    const double2 total = block_sum(make_double2(norm2, 0.));
    if (!threadIdx.x) {
        beta = sqrt(total.x);
        if (!blockIdx.x) ab[2*k-1] = make_double2(beta, 0.);
    }
    __syncthreads();
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (k < count && i < n) {
        const double scale = 1. / fmax(beta, 1.e-30);
        const double2 a = load(z[i]);
        q[k*n+i] = store(make_double2(scale*a.x, scale*a.y));
    }
}
"""


@lru_cache(maxsize=16)
def _kernels(xp: Any, device: int, real: bool) -> tuple[Any, Any, Any]:
    module = xp.RawModule(code=_REORTH, options=("-DMQ_REAL",) if real else ())
    return (
        module.get_function("mq_project"),
        module.get_function("mq_remove_projection"),
        module.get_function("mq_normalize"),
    )


class _Reorth:
    """Workspace reused for all vectors of a local CUDA Krylov basis."""

    def __init__(self, xp: Any, count: int, n: int, real: bool) -> None:
        self.project, self.remove, self.unit = _kernels(xp, xp.cuda.Device().id, real)
        self.count = np.int32(count)
        self.n = np.int64(n)
        self.grid = ((n + 127) // 128,)
        self.partial = xp.empty(self.grid, dtype=xp.float64)
        self.coeff = xp.empty(count, dtype=xp.complex128)

    def __call__(self, basis: Any, z: Any, recurrence: Any, k: int) -> None:
        block = (128,)
        for p in (np.int32(0), np.int32(1)):
            self.project((k,), block, (basis, z, self.coeff, recurrence, self.n, np.int32(k), p))
            self.remove(
                self.grid, block, (basis, z, self.coeff, self.partial, self.n, np.int32(k), p)
            )
        self.unit(
            self.grid, block, (basis, z, self.partial, recurrence, self.n, np.int32(k), self.count)
        )


def _use_cuda_kernels(xp: Any, n: int) -> bool:
    return xp is not np and n <= 16384 and not xp.cuda.runtime.is_hip


def _backend(name: str) -> Any:
    if name == "numpy":
        return np
    if name not in ("cuda", "rocm"):
        raise ValueError("Use 'cuda', 'rocm' or 'numpy' for backend.")
    xp = _xp()
    if bool(xp.cuda.runtime.is_hip) != (name == "rocm"):
        raise RuntimeError(f"Installed CuPy runtime does not match backend={name!r}.")
    return xp


class _Local:
    """Factorized effective Hamiltonian acting by a batch of matrix products."""

    def __init__(
        self, xp: Any, left: Any, right: Any, cuda_fusion: bool, pair: PairAction | None = None
    ) -> None:
        self.cuda_fusion = cuda_fusion
        self.xp = xp
        self.pair = pair
        self.left = left
        self.right_t = right.transpose(0, 2, 1)
        self.shape = a, b = left.shape[1], right.shape[1]
        # Short Krylov vectors are dispatch-bound. Prepack once per solve
        # so one GEMM produces Y[i,g,j] and the next sums over (g,j).
        # Bound extra packed copies. At very large bonds stream over
        # channels to avoid two channel-sized batches of intermediates.
        # On the L4 the packing cost outweighed the reduction in launches
        # at 256 x 256. Keep the larger limit for CPU BLAS.
        pack_limit = 256 if xp is np else 128
        self.packed = pair is None and 32 < a * b and max(a, b) <= pack_limit
        intermediate = a * b * left.shape[0] * left.dtype.itemsize
        self.stream = not self.packed and intermediate > 64 * 1024**2
        if self.packed:
            self.packed_left = xp.ascontiguousarray(left.transpose(1, 0, 2)).reshape(-1, a)
            self.packed_right = xp.ascontiguousarray(self.right_t).reshape(-1, b)

    def action(self, v: Any) -> Any:
        if self.pair is not None:
            return self.pair(v)
        if self.packed:
            tmp = self.packed_left @ v.reshape(self.shape)
            return (tmp.reshape(self.shape[0], -1) @ self.packed_right).reshape(-1)
        x = v.reshape(self.shape)
        if self.stream:
            xp = self.xp
            if xp is not np and not xp.cuda.runtime.is_hip:
                # Accumulate directly into one C-order result. In particular,
                # avoid materializing g matrices or a third matrix for +=.
                gemm = import_module("cupy.cublas").gemm
                tmp = xp.empty(self.shape, dtype=x.dtype)
                out = xp.empty_like(tmp)
                for g in range(self.left.shape[0]):
                    xp.matmul(self.left[g], x, out=tmp)
                    gemm("N", "T", tmp, self.right_t[g].T, out=out, beta=float(g != 0))
                return out.reshape(-1)
            y = (self.left[0] @ x) @ self.right_t[0]
            for g in range(1, self.left.shape[0]):
                y += (self.left[g] @ x) @ self.right_t[g]
            return y.reshape(-1)
        return ((self.left @ x) @ self.right_t).sum(axis=0).reshape(-1)

    def solve(
        self,
        x: Any,
        tau: float | None,
        dimension: int,
        tol: float,
        restarts: int,
        rng: Any,
        jitter: float,
    ) -> tuple[Any, float]:
        xp = self.xp
        size = x.size
        if tau == 0:
            return x, 0.0
        if size <= 32:
            # Tiny local problems only. The MPO channel is the summation axis.
            g, a, _ = self.left.shape
            b = self.shape[1]
            h = self.left.reshape(g, -1).T @ self.right_t.reshape(g, -1)
            h = h.reshape(a, a, b, b).transpose(0, 3, 1, 2).reshape(size, size)
            if not bool(xp.allclose(h, h.conj().T, atol=1e-10, rtol=1e-9)):
                raise ValueError("The local Hamiltonian must be Hermitian.")
            values, vectors = xp.linalg.eigh(h)
            if tau is None:
                v = vectors[:, 0]
                return v, float(xp.linalg.norm(h @ v - values[0] * v))
            return vectors @ (xp.exp(-1j * tau * values) * (vectors.conj().T @ x)), 0.0

        if tau is None and jitter:
            noise = rng.standard_normal(size) + 1j * rng.standard_normal(size)
            x = x + (jitter / np.sqrt(2 * size)) * noise
        if tau is None:
            for _ in range(restarts):
                x, residual, energy = self._krylov(x, None, dimension, tol)
                if residual <= tol * (1 + abs(energy)):
                    break
            return x, residual
        remaining = step = tau
        for _ in range(4096):
            if abs(step) >= abs(remaining):
                step = remaining
            y, defect, _ = self._krylov(x, step, dimension, tol)
            if defect > tol:
                step /= 2
                if step == 0 or abs(step) < abs(tau) / 4096:
                    break
                continue
            x = y
            if remaining == step:
                return x, 0.0
            remaining -= step
        raise ArithmeticError("TDVP failed to converge. Increase krylov_dimension or decrease dt.")

    def _krylov(
        self, x: Any, tau: float | None, dimension: int, tol: float
    ) -> tuple[Any, float, float]:
        xp = self.xp
        n = x.size
        count = min(dimension, n)
        basis = xp.empty((count, n), dtype=x.dtype)
        recurrence = xp.empty((count, 2), dtype=xp.complex128)
        basis[0] = x / xp.linalg.norm(x)
        # For large vectors use optimized GEMV reductions across many blocks.
        # Moderate dimensions are dominated by launch and allocation overhead.
        fuse = self.cuda_fusion and _use_cuda_kernels(xp, n)
        fused = _Reorth(xp, count, n, x.dtype.kind == "f") if fuse else None
        for j in range(count):
            v = basis[j]
            z = self.action(v)
            k = j + 1
            if fused is not None:
                fused(basis, xp.ascontiguousarray(z), recurrence, k)
            else:
                recurrence[j, 0] = xp.vdot(v, z)
                q = basis[:k]
                for _ in range(2):
                    z -= (q @ z.conj()).conj() @ q
                beta = xp.linalg.norm(z)
                recurrence[j, 1] = beta
                if k < count:
                    basis[k] = z / xp.maximum(beta, 1e-30)
            # For large local states the next dense action costs much more
            # than a scalar transfer. Detect early invariant spaces promptly.
            early_check = n >= 65536 and k in (1, 2, 4)
            if k < count and k % 8 and not early_check:
                continue
            # Check once per small batch. Stop at the first invariant subspace,
            # ignoring any unused vectors computed past a breakdown.
            ab = _host(recurrence[:k])
            stop = np.flatnonzero(ab[:, 1].real <= 1e-14 * (1 + abs(ab[:, 0])))
            if stop.size:
                k = int(stop[0]) + 1
            if not np.isfinite(ab[:k]).all() or np.any(
                abs(ab[:k, 0].imag) > 1e-9 * (1 + abs(ab[:k, 0].real))
            ):
                raise ValueError("Non-finite or non-Hermitian Krylov projection.")
            off = np.diag(ab[: k - 1, 1].real, k=1)
            values, u = np.linalg.eigh(np.diag(ab[:k, 0].real) + off + off.T)
            energy = float(values[0])
            coeff = u[:, 0] if tau is None else u @ (u[0] * np.exp(-1j * tau * values))
            defect = float(abs(ab[k - 1, 1] * coeff[-1]))
            if not isfinite(defect) or not np.isfinite(coeff).all():
                raise ArithmeticError("Non-finite Krylov coefficients.")
            target = tol * (1 + abs(energy)) if tau is None else tol
            if defect <= target or stop.size or k == count:
                y = xp.asarray(coeff, dtype=basis.dtype) @ basis[:k]
                if tau is None:
                    defect = float(xp.linalg.norm(self.action(y) - energy * y))
                return y, defect, energy
        raise ArithmeticError("Empty Krylov basis.")


def _split_svd(xp: Any, theta: Any) -> tuple[Any, Any, Any]:
    """Retry an unconverged CPU SVD with the two matrix axes exchanged."""
    try:
        u, s, vh = xp.linalg.svd(theta, full_matrices=False)
        return u, s, vh
    except np.linalg.LinAlgError:
        # Degenerate spectra can fail in one orientation on Accelerate.
        # Transposing the factors back also works for complex coefficients.
        if xp is not np or not np.isfinite(theta).all():
            raise
        vt, s, ut = np.linalg.svd(theta.T, full_matrices=False)
        return ut.T, s, vt.T


class _Sweep:
    def __init__(
        self,
        h: OperatorMPO,
        initial: GpuMPS | MPS,
        backend: str,
        max_bond: int,
        cutoff: float,
        dimension: int,
        tol: float,
        restarts: int = 1,
        jitter: float = 0.0,
        seed: int = 19,
        cuda_fusion: bool = True,
        real_if_possible: bool = False,
    ) -> None:
        self.cuda_fusion = cuda_fusion
        self.cap, self.cutoff = _truncation(max_bond, cutoff)
        self.dimension, self.tol = index(dimension), float(tol)
        self.restarts, self.jitter = index(restarts), float(jitter)
        if self.dimension < 2 or not isfinite(tol) or tol <= 0:
            raise ValueError("Use krylov_dimension >= 2 and a positive finite tolerance.")
        if self.restarts < 1 or not isfinite(jitter) or jitter < 0:
            raise ValueError("Use positive local_restarts and finite nonnegative initial_jitter.")
        self.n = n = h.qubits()
        if isinstance(initial, GpuMPS):
            if backend == "numpy":
                raise ValueError("Call to_cpu() explicitly for a NumPy run.")
            data = initial._sites
        elif isinstance(initial, MPS):
            data = initial.tensors()
        else:
            raise TypeError("Expected an MPS or GpuMPS.")
        if len(data) != n or n < 2:
            raise ValueError("Two-site sweeps need matching chains of at least two sites.")
        self.xp = xp = _backend(backend)
        self.rng = xp.random.RandomState(index(seed)) if jitter else None
        weights = h.tensors()
        if any(not np.isfinite(w).all() for w in weights):
            raise ValueError("The Hamiltonian must have finite entries.")
        dtype = xp.complex128
        if real_if_possible and not jitter:
            real = _real_gauge(weights)
            if real is not None:
                # For resident input, check all sites with one scalar transfer.
                mod = xp if isinstance(initial, GpuMPS) else np
                if not bool(mod.stack([t.imag.any() for t in data]).any()):
                    weights, data, dtype = real, [t.real for t in data], xp.float64
        # Copy before changing gauge. Both backends track the center at site zero.
        self.sites = a = [xp.array(t, dtype=dtype, order="C", copy=True) for t in data]
        center = initial._center if isinstance(initial, GpuMPS) else n - 1
        for i in range(center, 0, -1):
            ldim, _, r = a[i].shape
            q, rmat = xp.linalg.qr(a[i].reshape(ldim, -1).T, mode="reduced")
            a[i - 1] = a[i - 1] @ rmat.T
            a[i] = q.T.reshape(-1, 2, r)
        if not abs(float(xp.linalg.norm(a[0])) - 1) < 1e-9:
            raise ValueError("The initial state must be normalized.")
        self.largest = max(t.shape[2] for t in a)
        self.discarded = 0.0
        self.residual = 0.0
        # MagicQ uses physical = bra + 2*ket. Prepack both directions once.
        self.wl: list[Any] = []
        self.wr: list[Any] = []
        self.plans: dict[int, PairPlan | None] = {}
        self.host_l: list[np.ndarray[Any, Any]] = []
        self.host_r: list[np.ndarray[Any, Any]] = []
        for w in weights:
            wl, _, wr = w.shape
            tensor = w.reshape(wl, 2, 2, wr)
            self.host_l.append(tensor.transpose(3, 2, 1, 0).reshape(-1, wl))
            self.host_r.append(tensor.transpose(0, 2, 1, 3).reshape(-1, wr))
            self.wl.append(xp.asarray(self.host_l[-1]))
            self.wr.append(xp.asarray(self.host_r[-1]))
        self.env: list[Any] = [None] * (n + 1)
        self.env[0] = self.env[n] = xp.ones((1, 1, 1), dtype=dtype)
        for i in range(n - 1, 0, -1):
            self.env[i] = self.transfer(i, False)

    def transfer(self, i: int, left: bool, matrix: Any = None) -> Any:
        site = self.sites[i]
        env = self.env[i if left else i + 1]
        if matrix is None:
            dims = site.shape[0], site.shape[2]
            if min(dims) >= 128 and max(dims) >= 256:
                plan = compile_transfer((self.host_l if left else self.host_r)[i])
                if plan is not None:
                    return advance(self.xp, plan, env, site, left)
            matrix = _project(env, (self.wl if left else self.wr)[i], left)
        return _advance(matrix, site, left)

    def pair_action(self, i: int) -> PairAction | None:
        lhs, rhs = self.env[i], self.env[i + 2]
        d, e = lhs.shape[1], rhs.shape[1]
        if min(d, e) < 128 or max(d, e) < 256:
            return None
        if i not in self.plans:
            self.plans[i] = compile_pair(self.host_l[i], self.host_r[i + 1])
        plan = self.plans[i]
        if plan is None:
            return None
        dl = dr = None
        if plan.dense:
            indices = [4 * g + p for g in plan.dense for p in range(4)]
            dl = _project(lhs, self.xp.asarray(self.host_l[i][indices]), True)
            dr = _project(rhs, self.xp.asarray(self.host_r[i + 1][indices]), False)
        return PairAction(self.xp, plan, lhs, rhs, dl, dr)

    def energy(self) -> float:
        e = _advance(_project(self.env[1], self.wr[0], False), self.sites[0], False)
        value = complex(e.item())
        if not isfinite(value.real) or not abs(value.imag) <= 1e-9 * (1 + abs(value.real)):
            raise ValueError("A Hermitian Hamiltonian with finite expectation is required.")
        return value.real

    def optimize(
        self, left: Any, right: Any, x: Any, tau: float | None, pair: PairAction | None = None
    ) -> Any:
        local = _Local(self.xp, left, right, self.cuda_fusion, pair)
        v, res = local.solve(
            x.reshape(-1), tau, self.dimension, self.tol, self.restarts, self.rng, self.jitter
        )
        if not isfinite(res):
            raise ArithmeticError("Non-finite Ritz residual.")
        self.residual = max(self.residual, res)
        return v.reshape(x.shape)

    def run(self, tau: float | None) -> float:
        a, env, xp = self.sites, self.env, self.xp
        self.residual = 0.0
        loss = 0.0
        for forward in (True, False):
            for i in range(self.n - 1) if forward else range(self.n - 2, -1, -1):
                pair = self.pair_action(i) if tau is None else None
                left = _project(env[i], self.wl[i], True) if pair is None else env[i]
                right = _project(env[i + 2], self.wr[i + 1], False) if pair is None else env[i + 2]
                ldim, _, bond = a[i].shape
                r = a[i + 1].shape[2]
                theta = a[i].reshape(-1, bond) @ a[i + 1].reshape(bond, -1)
                theta = self.optimize(left, right, theta, tau, pair)
                structured = pair is not None
                del pair
                u, s, vh = _split_svd(xp, theta)
                k, norm, discarded = _split_count(s, self.cap, self.cutoff)
                loss += discarded
                self.largest = max(k, self.largest)
                # A sliced orthogonal factor can otherwise keep a whole
                # untruncated SVD alive for the rest of the sweep.
                if k < s.size:
                    u = u[:, :k].copy() if forward else u[:, :k]
                    vh = vh[:k] if forward else vh[:k].copy()
                s = s[:k] / norm
                a[i] = (u if forward else u * s).reshape(ldim, 2, k)
                a[i + 1] = (s[:, None] * vh if forward else vh).reshape(k, 2, r)
                # A single environment array is sufficient. Replace the stale
                # entry across this bond as the orthogonality center moves.
                if forward:
                    env[i + 1] = self.transfer(i, True, None if structured else left)
                    if tau is not None and i + 2 < self.n:
                        a[i + 1] = self.optimize(env[i + 1], right, a[i + 1], -tau)
                else:
                    env[i + 1] = self.transfer(i + 1, False, None if structured else right)
                    if tau is not None and i > 0:
                        a[i] = self.optimize(left, env[i + 1], a[i], -tau)
                del theta, u, s, vh, left, right
        self.discarded += loss
        return loss

    def result(self) -> GpuMPS | MPS:
        if self.xp is np:
            return MPS([np.ascontiguousarray(t, dtype=np.complex128) for t in self.sites])
        # The final backward sweep already put the state in right-canonical
        # form. Avoid another upload, copy and QR pass through the chain.
        out = GpuMPS.__new__(GpuMPS)
        for i, t in enumerate(self.sites):
            self.sites[i] = t.astype(self.xp.complex128, copy=False)
        out._sites, out._center = self.sites, 0
        out.largest_bond = self.largest
        out.discarded_weight_sum = self.discarded
        return out


def dmrg(
    hamiltonian: OperatorMPO,
    initial: GpuMPS | MPS,
    *,
    sweeps: int = 4,
    max_bond: int = 64,
    cutoff: float = 1e-12,
    krylov_dimension: int = 32,
    tolerance: float = 1e-10,
    local_restarts: int = 4,
    initial_jitter: float = 1e-3,
    seed: int = 19,
    early_stop: bool = True,
    backend: str = "cuda",
    cuda_fusion: bool = True,
    real_if_possible: bool = True,
) -> GroundState:
    """Minimize a Hermitian MPO by two-site DMRG. The input is unchanged.

    max_bond=0 removes the hard cap. initial_jitter perturbs local Krylov
    seeds to help escape excited invariant subspaces. A small energy change
    between sweeps does not certify the global minimum. Set early_stop=False
    to execute exactly the requested number of sweeps. Set cuda_fusion=False
    for library-only CUDA reorthogonalization. With initial_jitter=0,
    real_if_possible permits FP64 storage for exactly real input and
    a real-gauge MPO. Set it to False to force complex128 throughout.
    """
    if index(sweeps) < 1:
        raise ValueError("Use at least one sweep.")
    solver = _Sweep(
        hamiltonian,
        initial,
        backend,
        max_bond,
        cutoff,
        krylov_dimension,
        tolerance,
        local_restarts,
        initial_jitter,
        seed,
        cuda_fusion,
        real_if_possible,
    )
    history: list[float] = []
    converged = False
    for _ in range(sweeps):
        loss = solver.run(None)
        history.append(solver.energy())
        target = tolerance * (1 + abs(history[-1]))
        converged = (
            len(history) > 1
            and abs(history[-1] - history[-2]) <= target
            and solver.residual <= target
        )
        if early_stop and converged:
            break
    return GroundState(solver.result(), history, solver.residual, loss, converged, solver.largest)


def tdvp(
    hamiltonian: OperatorMPO,
    initial: GpuMPS | MPS,
    dt: float,
    steps: int,
    *,
    max_bond: int = 64,
    cutoff: float = 1e-12,
    krylov_dimension: int = 24,
    tolerance: float = 1e-10,
    backend: str = "cuda",
    cuda_fusion: bool = True,
) -> TimeEvolution:
    """Symmetric two-site real-time TDVP with adaptive local Lanczos propagation.

    Positive or negative dt is allowed. The backward one-site evolution
    subtracts the overlapping tangent projections at every interior site.
    Set cuda_fusion=False for library-only CUDA reorthogonalization.
    """
    if index(steps) < 1 or not isfinite(dt * steps):
        raise ValueError("Use a finite evolution time and at least one step.")
    solver = _Sweep(
        hamiltonian,
        initial,
        backend,
        max_bond,
        cutoff,
        krylov_dimension,
        tolerance,
        cuda_fusion=cuda_fusion,
    )
    energies = [solver.energy()]
    for _ in range(steps):
        solver.run(dt / 2)
        energies.append(solver.energy())
    return TimeEvolution(
        solver.result(),
        [dt * i for i in range(steps + 1)],
        energies,
        solver.discarded,
        solver.largest,
    )


def _batch(
    jobs: Sequence[tuple[OperatorMPO, MPS]],
    devices: Sequence[int] | None,
    backend: str,
    evolve: bool,
    options: dict[str, Any],
) -> list[Any]:
    from .multi_gpu import _run

    inputs = tuple(jobs)
    if not inputs or not all(isinstance(h, OperatorMPO) and isinstance(s, MPS) for h, s in inputs):
        raise ValueError("Supply nonempty (OperatorMPO, host MPS) pairs.")
    xp = _backend(backend)

    def worker(lo: int, hi: int) -> list[Any]:
        results = []
        for h, state in inputs[lo:hi]:
            result = (
                tdvp(h, state, backend=backend, **options)
                if evolve
                else dmrg(h, state, backend=backend, **options)
            )
            if isinstance(result.state, GpuMPS):
                result = replace(result, state=result.state.to_cpu())
            results.append(result)
        return results

    if xp is np:
        if devices is not None:
            raise ValueError("Device IDs require a GPU backend.")
        return worker(0, len(inputs))
    return [r for group in _run(xp, devices, len(inputs), worker) for r in group]


def batch_dmrg(
    jobs: Sequence[tuple[OperatorMPO, MPS]],
    *,
    devices: Sequence[int] | None = None,
    backend: str = "cuda",
    **options: Any,
) -> list[GroundState]:
    """Solve independent (Hamiltonian, host MPS) pairs with shared DMRG options.

    Each entire chain runs on one device. Results contain host MPS objects
    in input order. Use backend="numpy" for serial CPU verification.
    """
    return _batch(jobs, devices, backend, False, options)


def batch_tdvp(
    jobs: Sequence[tuple[OperatorMPO, MPS]],
    dt: float,
    steps: int,
    *,
    devices: Sequence[int] | None = None,
    backend: str = "cuda",
    **options: Any,
) -> list[TimeEvolution]:
    """Evolve independent host chains and return ordered results with host MPS objects."""
    return _batch(jobs, devices, backend, True, dict(options, dt=dt, steps=steps))
