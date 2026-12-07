// Magic measures of dense states, including the borrowed NumPy path.
#include "common.hpp"
#include "core/views.hpp"
#include <nanobind/stl/optional.h>
#include <nanobind/stl/vector.h>

namespace magicq::python {
using namespace nb::literals;

namespace {
// moments() and fourth_moment() on a borrowed NumPy array. The array is read in place:
// it must already be complex128, C-contiguous, aligned and on the CPU (no implicit cast or
// copy), and the caller must not write to it until the call returns. Validation is that of
// State(...) for a vector and Density.from_matrix(...) for a square matrix.
template <class F> auto borrowed_vector(const VectorIn &a, F &&f) {
    require_aligned(a.data());
    const Complex *data = a.data();
    const std::size_t size = a.shape(0);
    nb::gil_scoped_release unlocked;
    return f(detail::borrow_state(data, size));
}
template <class F> auto borrowed_matrix(const MatrixIn &a, F &&f) {
    require_aligned(a.data());
    const Complex *data = a.data();
    const std::size_t rows = a.shape(0), cols = a.shape(1);
    nb::gil_scoped_release unlocked;
    return f(detail::borrow_density(data, rows, cols));
}
const char *borrow_note = "A NumPy array is read in place without a copy. It must be complex128, "
                          "C-contiguous and aligned; other arrays raise TypeError.";
} // namespace

void bind_measures(nb::module_ &m) {
    // ---- Pauli moments --------------------------------------------------------------------
    m.def(
        "moments",
        [](const PyState &s, unsigned threads) {
            return read(s, [&](const State &v) { return moments(v, threads); });
        },
        "state"_a, "threads"_a = 1,
        "Exact purity, fourth Pauli moment, SRE2 and W2 from the paired XOR fast "
        "Walsh-Hadamard transform. threads=0 uses the available CPUs.");
    m.def(
        "moments",
        [](const PyDensity &r, unsigned threads) {
            return read(r, [&](const Density &v) { return moments(v, threads); });
        },
        "state"_a, "threads"_a = 1);
    m.def(
        "moments",
        [](const VectorIn &a, unsigned threads) {
            return borrowed_vector(a, [&](const auto &v) { return detail::moments(v, threads); });
        },
        "state"_a.noconvert(), "threads"_a = 1, borrow_note);
    m.def(
        "moments",
        [](const MatrixIn &a, unsigned threads) {
            return borrowed_matrix(a, [&](const auto &v) { return detail::moments(v, threads); });
        },
        "state"_a.noconvert(), "threads"_a = 1);

    m.def(
        "fourth_moment",
        [](const PyState &s, unsigned threads) {
            return read(s, [&](const State &v) { return fourth_moment(v, threads); });
        },
        "state"_a, "threads"_a = 1,
        "Scalar 2^-N sum_P tr(rho P)^4, without the weight spectrum.");
    m.def(
        "fourth_moment",
        [](const PyDensity &r, unsigned threads) {
            return read(r, [&](const Density &v) { return fourth_moment(v, threads); });
        },
        "state"_a, "threads"_a = 1);
    m.def(
        "fourth_moment",
        [](const VectorIn &a, unsigned threads) {
            return borrowed_vector(a, [&](const auto &v) { return detail::fourth_moment(v, threads); });
        },
        "state"_a.noconvert(), "threads"_a = 1, borrow_note);
    m.def(
        "fourth_moment",
        [](const MatrixIn &a, unsigned threads) {
            return borrowed_matrix(a, [&](const auto &v) { return detail::fourth_moment(v, threads); });
        },
        "state"_a.noconvert(), "threads"_a = 1);

    m.def(
        "reference_moments",
        [](const PyState &s) { return read(s, [](const State &v) { return reference_moments(v); }); },
        "state"_a, "Pauli-by-Pauli reference of moments(), for checks on small registers.");
    m.def(
        "reference_moments",
        [](const PyDensity &r) { return read(r, [](const Density &v) { return reference_moments(v); }); },
        "state"_a);
    m.def(
        "pauli_expectation",
        [](const PyState &s, std::size_t x, std::size_t z) {
            return read(s, [&](const State &v) { return pauli_expectation(v, x, z); });
        },
        "state"_a, "x"_a, "z"_a, "tr(rho X^x Z^z) up to the phase that makes the string Hermitian.");
    m.def(
        "pauli_expectation",
        [](const PyDensity &r, std::size_t x, std::size_t z) {
            return read(r, [&](const Density &v) { return pauli_expectation(v, x, z); });
        },
        "state"_a, "x"_a, "z"_a);

    // ---- Pure-state measures ------------------------------------------------------------------
    const std::size_t bell_cap = std::size_t{1} << 24;
    m.def(
        "bell_magic",
        [](const PyState &s, std::size_t max_paulis) {
            return read(s, [&](const State &v) { return bell_magic(v, max_paulis); });
        },
        "state"_a, "max_paulis"_a = bell_cap, "Exact pure-state Bell magic.");
    m.def(
        "renyi_entropies",
        [](const PyState &s, std::vector<double> orders, double zero_tolerance) {
            return read(s, [&](const State &v) { return renyi_entropies(v, orders, zero_tolerance); });
        },
        "state"_a, "orders"_a, "zero_tolerance"_a = -1.0,
        "Pure-state stabilizer Renyi entropies in bits.");
    m.def(
        "sample_fourth_blocks",
        [](const PyState &s, std::size_t draws, std::uint64_t seed) {
            return read(s, [&](const State &v) { return sample_fourth_blocks(v, draws, seed); });
        },
        "state"_a, "draws"_a, "seed"_a);

    // ---- Mixed-state measures -----------------------------------------------------------------
    m.def(
        "mixed_witnesses",
        [](const PyDensity &r, std::vector<double> orders) {
            return read(r, [&](const Density &v) { return mixed_witnesses(v, orders); });
        },
        "state"_a, "orders"_a,
        "Haug-Tarabunga witnesses for orders >= 1/2 from one Pauli sweep. A positive witness "
        "certifies magic.");
    m.def(
        "mixed_witnesses",
        [](const PyPauliDensity &r, std::vector<double> orders) {
            return read(r, [&](const PauliDensity &v) { return mixed_witnesses(v, orders); });
        },
        "state"_a, "orders"_a);
    m.def(
        "mixed_bell_magic",
        [](const PyDensity &r, std::size_t max_paulis) {
            return read(r, [&](const Density &v) { return mixed_bell_magic(v, max_paulis); });
        },
        "state"_a, "max_paulis"_a = bell_cap);
    m.def(
        "mixed_bell_magic",
        [](const PyPauliDensity &r, std::size_t max_paulis) {
            return read(r, [&](const PauliDensity &v) { return mixed_bell_magic(v, max_paulis); });
        },
        "state"_a, "max_paulis"_a = bell_cap);
    m.def(
        "robustness",
        [](const PyDensity &r) { return read(r, [](const Density &v) { return robustness(v); }); },
        "state"_a,
        "Exact robustness of magic for one to three qubits; larger registers raise ValueError.");
    m.def(
        "charge_asymmetry",
        [](const PyDensity &r) { return read(r, [](const Density &v) { return charge_asymmetry(v); }); },
        "subsystem"_a);
    m.def(
        "mana_qutrit",
        [](const MatrixIn &matrix) {
            auto rho = copy_square(matrix, "qutrit density matrix");
            nb::gil_scoped_release unlocked;
            return mana_qutrit(rho);
        },
        "matrix"_a, "Mana of a qutrit density matrix in bits. The matrix is copied.");
    m.def(
        "mana_qutrit_state",
        [](const VectorIn &amplitudes) {
            auto psi = copy_vector(amplitudes);
            nb::gil_scoped_release unlocked;
            return mana_qutrit_state(psi);
        },
        "amplitudes"_a, "Mana of a normalized qutrit state in bits. The vector is copied.");

    m.def(
        "tune_threads",
        [](const PyState &s, std::vector<unsigned> candidates, unsigned rounds) {
            return read(s, [&](const State &v) { return tune_threads(v, candidates, rounds); });
        },
        "state"_a, "candidates"_a, "rounds"_a = 5);
    m.def(
        "tune_threads",
        [](const PyDensity &r, std::vector<unsigned> candidates, unsigned rounds) {
            return read(r, [&](const Density &v) { return tune_threads(v, candidates, rounds); });
        },
        "state"_a, "candidates"_a, "rounds"_a = 5);
}
} // namespace magicq::python
