"""GIL release and the reader/writer guard of mutable MagicQ objects."""

from __future__ import annotations

import subprocess
import sys
import time

import numpy as np
import pytest
from pauli_oracle import random_amplitudes, random_density
from workers import TIMEOUT, Worker, run_all

import magicq

IDENTITY = magicq.Gate([0], np.eye(2))
EXACT = magicq.Truncation(max_bond=0, cutoff=0.0)


def entangling_layers(n: int, layers: int) -> magicq.Circuit:
    circuit = magicq.Circuit(n)
    for layer in range(layers):
        for q in range(n):
            circuit.h(q).t(q)
        for q in range(layer % 2, n - 1, 2):
            circuit.cnot(q, q + 1)
    return circuit


def run_while(target, probe, timeout: float = TIMEOUT):
    """Run target() in a background thread and call probe() until that thread ends.

    Returns the ConcurrentAccessErrors raised by probe(). Any exception of target() is
    re-raised here, and a thread still running after timeout seconds fails the test.
    """
    errors: list[magicq.ConcurrentAccessError] = []
    worker = Worker(target)
    worker.start()
    deadline = time.monotonic() + timeout
    while worker.is_alive() and time.monotonic() < deadline:
        try:
            probe()
        except magicq.ConcurrentAccessError as error:
            errors.append(error)
        time.sleep(0)
    worker.finish(max(0.0, deadline - time.monotonic()))
    return errors


def test_heavy_kernel_releases_the_gil(rng):
    psi = magicq.State(random_amplitudes(13, rng))
    ticks = []
    errors = run_while(lambda: magicq.moments(psi), lambda: ticks.append(1))
    assert not errors
    assert len(ticks) > 1  # the main thread ran Python code during the native call


def test_mutation_during_a_read_is_refused(rng):
    psi = magicq.State(random_amplitudes(13, rng))
    expected = magicq.moments(psi)
    result = []
    errors = run_while(lambda: result.append(magicq.moments(psi)), lambda: psi.apply(IDENTITY))
    assert errors, "a mutation overlapped the computation without being refused"
    assert "in use" in str(errors[0])
    assert isinstance(errors[0], RuntimeError)
    assert result[0].fourth_moment == pytest.approx(expected.fourth_moment, rel=1e-14)


def test_read_during_a_mutation_is_refused(rng):
    psi = magicq.State(random_amplitudes(20, rng))
    circuit = magicq.Circuit(20)
    for _ in range(12):
        for q in range(20):
            circuit.h(q)
    errors = run_while(lambda: circuit.apply(psi), lambda: psi.probability(0))
    assert errors and "being modified" in str(errors[0])
    # 12 Hadamard layers equal the identity, and the refused reads changed nothing.
    assert np.linalg.norm(psi.amplitudes()) == pytest.approx(1.0)


def test_circuit_cannot_change_while_it_is_applied(rng):
    psi = magicq.State(random_amplitudes(20, rng))
    circuit = magicq.Circuit(20)
    for q in range(20):
        circuit.h(q).h(q)
    for _ in range(4):
        circuit.add(magicq.Gate([0], np.eye(2)))
    length = len(circuit)
    errors = run_while(lambda: circuit.apply(psi), lambda: circuit.x(0))
    assert errors
    # Only refused calls overlapped the application; calls after it may have succeeded.
    assert len(circuit) >= length


@pytest.mark.parametrize("accessor", ["qubits", "repr"])
@pytest.mark.parametrize("kind", ["MPS", "MPO"])
def test_network_size_read_during_a_mutation_is_refused(kind, accessor):
    # MPS/MPO.apply replaces the site vector whose length qubits() and repr() report. Each
    # accessor is probed on its own, so a missing guard in either one fails its own case.
    n = 12 if kind == "MPS" else 6
    network = magicq.MPS.product("0" * n)
    if kind == "MPO":
        network = magicq.MPO.pure(network)
    read = network.qubits if accessor == "qubits" else lambda: repr(network)
    circuit = entangling_layers(n, 24)
    errors = run_while(lambda: network.apply(circuit, EXACT), read)
    assert errors and "being modified" in str(errors[0])
    assert network.qubits() == n
    assert repr(network) == f"<magicq.{kind} qubits={n}>"


SMALL_STACK_CHILD = """
import threading
import magicq

def run():
    exact = magicq.Truncation(max_bond=0, cutoff=0.0)
    for n, kind in ((12, "MPS"), (6, "MPO")):
        circuit = magicq.Circuit(n)
        for layer in range(24):
            for q in range(n):
                circuit.h(q).t(q)
            for q in range(layer % 2, n - 1, 2):
                circuit.cnot(q, q + 1)
        network = magicq.MPS.product("0" * n)
        if kind == "MPO":
            network = magicq.MPO.pure(network)
        network.apply(circuit, exact)

threading.stack_size(128 * 1024)
worker = threading.Thread(target=run)
worker.start()
worker.join()
"""


def test_network_application_fits_small_thread_stacks():
    # musl starts threads with 128 KiB stacks, and CPython 3.13 and older keep that size for
    # Python threads there. On Linux the child's stack limit also sizes the worker threads that
    # MagicQ starts itself; elsewhere only the calling Python thread runs on a small stack.
    command = [sys.executable, "-c", SMALL_STACK_CHILD]
    if sys.platform.startswith("linux"):
        command = ["sh", "-c", 'ulimit -s 128 && exec "$@"', "sh", *command]
    result = subprocess.run(command, capture_output=True, text=True, timeout=2 * TIMEOUT)
    assert result.returncode == 0, result.stderr[-2000:]


def longest_main_thread_pause(call) -> float:
    """Run call() in a worker thread; return the longest pause of the main thread during it.

    The pause is the largest gap between consecutive main-thread loop iterations inside the
    call, as a fraction of the call's duration. Native work that keeps the GIL stalls the main
    thread for about as long as the work itself.
    """
    window: list[float] = []
    ticks: list[float] = []

    def target():
        window.append(time.perf_counter())
        call()
        window.append(time.perf_counter())

    run_while(target, lambda: ticks.append(time.perf_counter()))
    start, end = window
    marks = [start, *(t for t in ticks if start < t < end), end]
    return max(b - a for a, b in zip(marks, marks[1:])) / (end - start)


def test_network_constructors_release_the_gil(rng):
    # Canonicalization (MPS) and the dense positivity check (MPO) take tens of milliseconds
    # here; with the GIL kept, the main thread would pause for nearly all of that time.
    mps_tensors = magicq.MPS.from_state(magicq.State(random_amplitudes(16, rng)), EXACT).tensors()
    rho = magicq.Density.from_matrix(random_density(6, rng, rank=8))
    mpo_tensors = magicq.MPO.from_density(rho, EXACT).tensors()
    # A busy runner can stall the main thread once by chance; a kept GIL stalls it every time,
    # so each constructor gets three attempts.
    for construct in (lambda: magicq.MPS(mps_tensors), lambda: magicq.MPO(mpo_tensors)):
        assert any(longest_main_thread_pause(construct) < 0.5 for _ in range(3))


def test_concurrent_reads_of_one_object(rng):
    rho = magicq.Density.from_matrix(np.eye(64) / 64)
    psi = magicq.State(random_amplitudes(11, rng))
    expected = magicq.moments(psi)
    out: list[float] = []

    def work():
        out.append(magicq.moments(psi).fourth_moment)
        out.append(magicq.moments(rho).purity)

    run_all(work, 4)
    assert out.count(expected.fourth_moment) == 4
    assert out.count(pytest.approx(1 / 64)) == 4


def test_guard_is_released_after_errors():
    rho = magicq.Density.maximally_mixed(1)
    with pytest.raises(ValueError):
        rho.depolarize(0, 2.0)
    rho.depolarize(0, 0.5)  # the failed call left the object writable
    with pytest.raises(ValueError):
        magicq.robustness(magicq.Density.maximally_mixed(4))
    assert magicq.robustness(rho) == pytest.approx(1.0)
