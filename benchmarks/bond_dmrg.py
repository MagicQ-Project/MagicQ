"""Full two-site DMRG on nested pairs with a certified final Schmidt rank."""

import argparse
import importlib.util
import inspect
import sys
import json
import math
import platform
import statistics
import time

import numpy as np

import magicq as mq
from magicq import gpu_sweeps


def problem(pairs, real=False):
    """Use an entangled seed with no central Bell pair and tunable outer amplitudes."""
    n = 2 * pairs
    terms = []
    sites = [None] * n
    for i in range(pairs):
        j = n - i - 1
        for pauli in "XZ":
            word = ["I"] * n
            word[i] = word[j] = pauli
            terms.append((-1.0, "".join(word)))

        size = 1 << i
        row = np.arange(size)
        if i == pairs - 1:
            # Both central sites transmit the virtual index in physical |0>.
            center = np.zeros((size, 2, size), dtype=np.complex128)
            center[row, 0, row] = 1
            sites[i], sites[j] = center, center.copy()
        else:
            left = np.zeros((size, 2, 2 * size), dtype=np.complex128)
            right = np.zeros((2 * size, 2, size), dtype=np.complex128)
            left[row, 0, 2 * row] = 0.96 if real else 0.8
            left[row, 1, 2 * row + 1] = 0.28 if real else 0.6j
            right[2 * row, 0, row] = right[2 * row + 1, 1, row] = 1
            sites[i], sites[j] = left, right
    return mq.OperatorMPO.pauli_sum(terms), sites


def reconstruct(sites, pairs):
    """Expand both halves separately, with one dense product across the cut."""
    if len(sites) != 2 * pairs:
        raise ValueError("Expected exactly two sites per pair")
    # The public MPS uses complex128 even for strictly real amplitudes.
    # A nonzero imaginary component, however small, keeps complex arithmetic.
    real = all(not np.any(a.imag) for a in sites)
    dtype = np.float64 if real else np.complex128
    left = right = np.ones((1, 1), dtype=dtype)
    for i in range(pairs):
        a, b = sites[i], sites[-1 - i]
        if real:
            a, b = np.ascontiguousarray(a.real), np.ascontiguousarray(b.real)
        left = (left @ a.reshape(a.shape[0], -1)).reshape(-1, a.shape[2])
        right = (b.reshape(-1, b.shape[2]) @ right).reshape(b.shape[0], -1)
    return (left @ right).ravel()


def hamiltonian_action(x, pairs):
    """Apply the Pauli sum in the computational basis without an MPO."""
    hx = np.zeros_like(x)
    for i in range(pairs):
        # Expose the two mirror bits as axes 1 and 3. Flipping both
        # applies XX. Their parity selects the sign of ZZ.
        shape = (1 << i, 2, -1, 2, 1 << i)
        src, dst = x.reshape(shape), hx.reshape(shape)
        dst -= src[:, ::-1, :, ::-1, :]
        for bit in (0, 1):
            dst[:, bit, :, bit, :] -= src[:, bit, :, bit, :]
            dst[:, bit, :, 1 - bit, :] += src[:, bit, :, 1 - bit, :]
    return hx


def check(sites, pairs):
    """Reconstruct on CPU and apply every Pauli pair directly in the bit basis."""
    chi = 1 << pairs
    x = reconstruct(sites, pairs)
    norm = float(np.linalg.norm(x))
    if not math.isfinite(norm) or norm == 0:
        raise ArithmeticError("Cannot normalize the output")
    x /= norm
    hx = hamiltonian_action(x, pairs)
    energy = np.vdot(x, hx)
    reverse = np.arange(chi).reshape((2,) * pairs).T.ravel()
    target = np.arange(chi) * chi + reverse
    overlap = x[target].sum() / math.sqrt(chi)
    # Subtract the nearest phase-aligned reference vector directly. This avoids
    # loss of precision in sqrt(2 - 2*abs(overlap)) near fidelity one.
    residual = float(np.linalg.norm(hx + 2 * pairs * x))
    phase = overlap / abs(overlap) if overlap else 1.0
    x[target] -= phase / math.sqrt(chi)
    distance = float(np.linalg.norm(x))
    return {
        "norm": norm,
        "energy": float(energy.real),
        "energy_error": float(abs(energy + 2 * pairs)),
        "residual": residual,
        "fidelity": float(abs(overlap) ** 2),
        "state_distance": distance,
        "min_schmidt_lower_bound": 1 / math.sqrt(chi) - distance,
        "final_center_bond": sites[pairs - 1].shape[2],
    }


def emit(**record):
    print(json.dumps(record, allow_nan=False), flush=True)


def profile(cp, solver, h, seed, controls):
    """Collect live bytes and stream events separately from timed solves."""
    from unittest.mock import patch

    pool = cp.get_default_memory_pool()
    floor = peak = pool.used_bytes()
    timings = {"action": [], "svd": []}
    splits = []

    def allocate(size):
        nonlocal peak
        ptr = pool.malloc(size)
        peak = max(peak, pool.used_bytes())
        return ptr

    def record(label, fn):
        def wrapped(*args, **kwargs):
            if label == "svd":
                splits.append([*args[0].shape, args[0].dtype.name])
            start, end = cp.cuda.Event(), cp.cuda.Event()
            start.record()
            result = fn(*args, **kwargs)
            end.record()
            timings[label].append((start, end))
            return result

        return wrapped

    with (
        cp.cuda.using_allocator(allocate),
        patch.object(solver._Local, "action", record("action", solver._Local.action)),
        patch.object(cp.linalg, "svd", record("svd", cp.linalg.svd)),
    ):
        result = solver.dmrg(h, seed, **controls)
        cp.cuda.get_current_stream().synchronize()
    n = h.qubits()
    if len(splits) != 2 * (n - 1) * controls["sweeps"]:
        raise ArithmeticError("Incomplete two-site sweeps")
    # Every directed pass crosses the central cut once, halfway through it.
    centers = splits[n // 2 - 1 :: n - 1]
    if any(shape[:2] != [controls["max_bond"]] * 2 for shape in centers):
        raise ArithmeticError("Unexpected center split dimensions")
    metrics = check([cp.asnumpy(t) for t in result.state._sites], n // 2)
    if not certified(result, metrics, controls):
        raise ArithmeticError("Instrumented solve failed independent certification")
    return dict(
        profile_checked=metrics,
        split_shapes=splits,
        pool_peak_bytes=peak,
        pool_initial_bytes=floor,
        profile_energy=result.sweep_energies[-1],
        counts={k: len(v) for k, v in timings.items()},
        event_ms={
            k: sum(cp.cuda.get_elapsed_time(x, y) for x, y in pairs) for k, pairs in timings.items()
        },
    )


def certified(result, metrics, controls):
    chi = controls["max_bond"]
    return (
        metrics["final_center_bond"] == result.largest_bond == chi
        and len(result.sweep_energies) == controls["sweeps"]
        and metrics["min_schmidt_lower_bound"] > 0
        and abs(metrics["norm"] - 1) < 1e-9
        and metrics["energy_error"] < 1e-9
        and metrics["residual"] < 1e-8
        and metrics["state_distance"] < 1e-8
        and abs(result.sweep_energies[-1] - metrics["energy"]) < 1e-9
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=["cuda", "rocm", "numpy"], default="cuda")
    p.add_argument("--pairs", type=int, choices=range(2, 12), default=10)
    p.add_argument("--sweeps", type=int, default=1)
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--real", action="store_true", help="Use a distinct real initial state")
    p.add_argument(
        "--force-complex",
        action="store_true",
        help="Disable real dispatch for a matched --real baseline",
    )
    p.add_argument(
        "--profile", action="store_true", help="Extra GPU solve for CuPy peak and events"
    )
    p.add_argument("--old", help="Path to an earlier gpu_sweeps.py for comparison")
    a = p.parse_args()
    if a.profile and a.backend == "numpy":
        p.error("--profile needs a GPU")
    gs = gpu_sweeps
    if a.old:
        spec = importlib.util.spec_from_file_location("magicq._old_sweeps", a.old)
        gs = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = gs
        spec.loader.exec_module(gs)
    if min(a.repeat, a.sweeps) < 1:
        p.error("Use positive repeat and sweep counts")
    chi = 1 << a.pairs
    if a.force_complex and not a.real:
        p.error("--force-complex needs --real")
    h, sites = problem(a.pairs, a.real)
    initial = check(sites, a.pairs)
    xx = 2 * 0.96 * 0.28 if a.real else 0.0
    seed_energy = -a.pairs - (a.pairs - 1) * xx
    seed_fidelity = (1 + xx) ** (a.pairs - 1) / chi
    if (
        initial["final_center_bond"] != chi // 2
        or abs(initial["norm"] - 1) > 1e-10
        or abs(initial["energy"] - seed_energy) > 1e-10
        or abs(initial["fidelity"] / seed_fidelity - 1) > 1e-9
    ):
        raise ArithmeticError("Incorrect initial state")
    device = {"python": platform.python_version(), "numpy": np.__version__}
    pool = None
    if a.backend == "numpy":
        seed = mq.MPS(sites)
    else:
        import cupy as cp

        from magicq.gpu_evolution import GpuMPS

        if bool(cp.cuda.runtime.is_hip) != (a.backend == "rocm"):
            raise RuntimeError("Requested backend disagrees with CuPy runtime")
        props = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
        device.update(
            name=str(props["name"]),
            cupy=cp.__version__,
            runtime=cp.cuda.runtime.runtimeGetVersion(),
            device_bytes=props["totalGlobalMem"],
        )
        seed = GpuMPS(sites)
        pool = cp.get_default_memory_pool()
        cp.cuda.get_current_stream().synchronize()
        pool.free_all_blocks()

    controls = dict(
        max_bond=chi,
        sweeps=a.sweeps,
        early_stop=False,
        initial_jitter=0.0,
        cutoff=1e-12,
        tolerance=1e-11,
        krylov_dimension=24,
        local_restarts=2,
        backend=a.backend,
    )
    if "real_if_possible" in inspect.signature(gs.dmrg).parameters:
        controls["real_if_possible"] = not a.force_complex
    emit(
        case="nested-xx-zz",
        pairs=a.pairs,
        input_dtype="complex128",
        device=device,
        real_seed=a.real,
        requested_trials=a.repeat,
        implementation="previous" if a.old else "current",
        magicq=getattr(mq, "__version__", None),
        controls=controls,
        initial=initial,
        exact_energy=-2 * a.pairs,
        required_rank=chi,
    )
    del sites
    timings = []
    for trial in range(a.repeat):
        if pool is not None:
            cp.cuda.get_current_stream().synchronize()
        start = time.perf_counter()
        result = gs.dmrg(h, seed, **controls)
        if pool is not None:
            cp.cuda.get_current_stream().synchronize()
        seconds = time.perf_counter() - start
        reserved = pool.total_bytes() if pool is not None else None
        arrays = (
            result.state.tensors() if pool is None else [cp.asnumpy(t) for t in result.state._sites]
        )
        metrics = check(arrays, a.pairs)
        passed = certified(result, metrics, controls)
        emit(
            trial=trial,
            seconds=seconds,
            pool_reserved_after_bytes=reserved,
            largest_bond=result.largest_bond,
            sweep_energies=result.sweep_energies,
            max_local_residual=result.max_local_residual,
            **metrics,
            passed=passed,
        )
        if not passed:
            raise SystemExit("Failed energy, residual or rank certification")
        timings.append(seconds)
        del result, arrays
    if a.profile:
        stats = profile(cp, gs, h, seed, controls)
        if abs(stats["profile_energy"] - metrics["energy"]) > 1e-9:
            raise ArithmeticError("Instrumented solve disagrees with reference")
        emit(**stats)
    emit(
        first_seconds=timings[0],
        median_after_first=statistics.median(timings[1:]) if len(timings) > 1 else None,
    )


if __name__ == "__main__":
    main()
