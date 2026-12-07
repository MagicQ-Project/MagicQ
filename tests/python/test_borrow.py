"""Borrowed NumPy input of moments() and fourth_moment(): exact, strict and copy-free."""

from __future__ import annotations

import gc
import sys

import numpy as np
import pytest
from pauli_oracle import oracle_moments, random_amplitudes, random_density
from workers import run_all

import magicq


def same(a: magicq.Moments, b: magicq.Moments) -> bool:
    return (
        a.purity == b.purity
        and a.fourth_moment == b.fourth_moment
        and a.sre2 == b.sre2
        and a.witness2 == b.witness2
        and list(a.weight_fourth) == list(b.weight_fourth)
    )


@pytest.mark.parametrize("n", [1, 3, 6])
def test_borrowed_vector_equals_owned_state(n, rng):
    a = random_amplitudes(n, rng)
    psi = magicq.State(a)
    for threads in (1, 2):
        assert same(magicq.moments(a, threads), magicq.moments(psi, threads))
        assert magicq.fourth_moment(a, threads) == magicq.fourth_moment(psi, threads)


@pytest.mark.parametrize("n", [1, 2, 4])
def test_borrowed_matrix_equals_owned_density(n, rng):
    m = random_density(n, rng)
    rho = magicq.Density.from_matrix(m)
    assert same(magicq.moments(m, 2), magicq.moments(rho, 2))
    assert magicq.fourth_moment(m) == magicq.fourth_moment(rho)
    expected = oracle_moments(m)
    assert magicq.moments(m).witness2 == pytest.approx(expected["witness2"], rel=1e-11)


def test_read_only_and_refcount(rng):
    a = random_amplitudes(4, rng)
    a.setflags(write=False)  # a borrow never writes
    before = sys.getrefcount(a)
    magicq.moments(a)
    magicq.fourth_moment(a)
    assert sys.getrefcount(a) == before  # no reference kept after the call


def test_temporary_array_stays_alive_for_the_call(rng):
    # The only reference to the array is the call argument.
    value = magicq.moments(np.ascontiguousarray(random_amplitudes(10, rng)), 2).purity
    gc.collect()
    assert value == pytest.approx(1.0)


@pytest.mark.parametrize(
    "make",
    [
        lambda a: a.astype(np.complex64),  # wrong dtype, no implicit cast
        lambda a: a.real.copy(),  # real dtype
        lambda a: np.repeat(a, 2)[::2],  # strided view
        lambda a: a.reshape(2, 2, 2),  # neither a vector nor a matrix
        lambda a: list(a),  # not an array
    ],
    ids=["complex64", "float64", "strided", "3d", "list"],
)
def test_borrowed_vector_rejects_without_conversion(make, rng):
    a = random_amplitudes(3, rng)
    with pytest.raises(TypeError):
        magicq.moments(make(a))
    with pytest.raises(TypeError):
        magicq.fourth_moment(make(a))


def test_borrowed_matrix_rejects_fortran_order_and_misalignment(rng):
    m = random_density(2, rng)
    with pytest.raises(TypeError):
        magicq.moments(np.asfortranarray(m))  # not C-contiguous
    raw = np.zeros(m.nbytes + 1, dtype=np.uint8)
    raw[1:] = np.frombuffer(m.tobytes(), dtype=np.uint8)
    # C-contiguous complex128 data at an odd address: rejected, never read unaligned.
    misaligned = np.frombuffer(raw.data, dtype=np.complex128, count=m.size, offset=1).reshape(m.shape)
    with pytest.raises(TypeError):
        magicq.moments(misaligned)


def test_owning_constructors_accept_misaligned_views(rng):
    a = random_amplitudes(2, rng)
    raw = np.zeros(a.nbytes + 1, dtype=np.uint8)
    view = np.frombuffer(raw.data, dtype=np.complex128, count=a.size, offset=1)
    raw[1:] = np.frombuffer(a.tobytes(), dtype=np.uint8)
    psi = magicq.State(view)  # byte copy, no typed unaligned read
    np.testing.assert_array_equal(psi.amplitudes(), a)


def test_borrowed_validation_matches_constructors():
    bad = np.array([1, 1], dtype=complex)
    with pytest.raises(ValueError, match="normalized"):
        magicq.moments(bad)
    with pytest.raises(ValueError, match="power of two"):
        magicq.moments(np.array([1, 0, 0], dtype=complex))
    with pytest.raises(ValueError, match="Hermitian"):
        magicq.moments(np.array([[0.5, 0.1j], [0.1j, 0.5]]))
    with pytest.raises(ValueError, match="positive"):
        magicq.fourth_moment(np.diag([1.5, -0.5]).astype(complex))
    with pytest.raises(ValueError, match="shape"):
        magicq.moments(np.zeros((2, 4), dtype=complex))
    with pytest.raises(ValueError, match="shape"):
        magicq.moments(np.array([[1, 0]], dtype=complex))
    with pytest.raises(ValueError):
        magicq.moments(np.zeros(0, dtype=complex))


def test_concurrent_borrows_of_one_array(rng):
    a = random_amplitudes(11, rng)
    a.setflags(write=False)
    expected = magicq.moments(a)
    results = []

    def work():
        results.append(magicq.moments(a))

    run_all(work, 4)
    assert len(results) == 4 and all(same(r, expected) for r in results)
