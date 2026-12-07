"""GIL release and the reader/writer guard of mutable MagicQ objects."""

from __future__ import annotations

import time

import numpy as np
import pytest
from pauli_oracle import random_amplitudes
from workers import TIMEOUT, Worker, run_all

import magicq

IDENTITY = magicq.Gate([0], np.eye(2))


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
