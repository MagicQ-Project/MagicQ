// Magic measures of dense states, including the borrowed NumPy path.
#include "common.hpp"
#include "core/views.hpp"
#include "magic/support_views.hpp"
#include "parallel/workers.hpp"
#include <array>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

namespace magicq::python {
using namespace nb::literals;

namespace {
// moments() and fourth_moment() on a borrowed NumPy array. The array is read in place:
// it must already be complex128, C-contiguous, aligned and on the CPU (no implicit cast or
// copy), and the caller must not write to it until the call returns. A vector is a pure state
// and a matrix a density matrix, validated as State(...) and Density.from_matrix(...) would.
// One binding takes both shapes, so the type stub has a single array signature: a type
// checker cannot tell two NDArray[complex128] overloads apart by their number of dimensions.
using ArrayIn = nb::ndarray<const Complex, nb::c_contig, nb::device::cpu>;
// Keep the strict type stub, but diagnose layout and dtype errors before entering a kernel.
using ArrayArg = nb::typed<nb::handle, ArrayIn>;
ArrayIn checked_array(ArrayArg input) {
    ArrayIn a;
    if (!nb::try_cast(input, a, false)) {
        auto attr = [&](const char *key) {
            return nb::cast<std::string>(nb::str(nb::getattr(input, key, nb::str("unknown"))));
        };
        const auto msg = "expected a C-contiguous complex128 CPU array, received shape " +
                         attr("shape") + ", dtype " + attr("dtype") + ", strides " + attr("strides") +
                         ". For NumPy use np.require(a, dtype=np.complex128, "
                         "requirements=['C', 'A']) to allow a copy.";
        throw nb::type_error(msg.c_str());
    }
    require_aligned(a.data());
    return a;
}
template <class F> auto borrowed(ArrayArg input, F &&f) {
    const auto a = checked_array(input);
    if (a.ndim() != 1 && a.ndim() != 2)
        throw nb::type_error("expected a state vector (D,) or density matrix (D, D). "
                             "Use batch_moments(array, kind='density') for a stack of matrices.");
    if (a.ndim() == 2 && a.shape(0) != a.shape(1))
        throw std::invalid_argument("density matrix must be square, got shape (" +
                                    std::to_string(a.shape(0)) + ", " + std::to_string(a.shape(1)) +
                                    "). Use batch_moments(array, kind='state') for rows of states.");
    const Complex *data = a.data();
    const bool matrix = a.ndim() == 2;
    const std::size_t rows = a.shape(0), cols = matrix ? a.shape(1) : 0;
    nb::gil_scoped_release unlocked;
    return matrix ? f(detail::borrow_density(data, rows, cols)) : f(detail::borrow_state(data, rows));
}
// Keep the weighted transform in the C++ core. Pack all profiles in one
// NumPy allocation without constructing a Python object for every mask.
nb::ndarray<nb::numpy, double> scan_support(const SupportMoments &table,
                                            const std::vector<std::vector<double>> &profiles,
                                            std::size_t max_rows) {
    const auto n = table.qubits();
    const auto masks = std::size_t{1} << n;
    detail::require(profiles.size() <= max_rows / masks,
                    "support scan exceeds max_rows; split the profiles into batches");
    const auto rows = profiles.size() * masks;
    std::vector<double> out;
    {
        nb::gil_scoped_release unlocked;
        for (const auto &profile : profiles)
            detail::require(profile.size() == n, "provide one probability per qubit in each profile");
        out.reserve(rows ? detail::mul(rows, 4) : 1);
        for (const auto &profile : profiles) {
            for (const auto &m : table.moments(profile)) {
                out.push_back(m.purity);
                out.push_back(m.fourth_moment);
                out.push_back(m.sre2);
                out.push_back(m.witness2);
            }
        }
    }
    const std::array<std::size_t, 3> shape{profiles.size(), masks, 4};
    return numpy_array(std::move(out), shape);
}

std::vector<Moments> batch_moments(ArrayArg input, const std::string &kind, unsigned threads) {
    const bool density = kind == "density";
    detail::require(density || kind == "state", "kind must be 'state' or 'density'");
    const auto a = checked_array(input);
    if (density)
        detail::require(a.ndim() == 3 && a.shape(1) == a.shape(2),
                        "kind='density' needs shape (batch, D, D)");
    else
        detail::require(a.ndim() == 2, "kind='state' needs shape (batch, D)");
    const std::size_t rows = a.shape(0), d = a.shape(1);
    detail::logdim(d);
    if (!rows)
        return {};
    const auto stride = density ? detail::mul(d, d) : d;
    detail::mul(rows, stride);
    const Complex *data = a.data();
    nb::gil_scoped_release unlocked;
    // Use one team across independent inputs. A single input keeps mask-level parallelism.
    // The dense workload grows quadratically in d, so B inputs cost about sqrt(B)*d
    // in the dimension-based automatic thread heuristic.
    const auto budget =
        threads ? threads
                : detail::automatic_threads(detail::mul(d, static_cast<std::size_t>(std::sqrt(rows))));
    const auto workers = std::min<std::size_t>(rows, budget);
    const unsigned inner = rows == 1 ? budget : 1;
    std::vector<Moments> out(rows);
    detail::run_workers(workers, [&](std::size_t t, const std::atomic<bool> &cancelled) {
        const auto size = rows / workers, extra = rows % workers;
        const auto begin = t * size + std::min(t, extra), end = begin + size + (t < extra);
        for (auto i = begin; i < end && !cancelled.load(std::memory_order_relaxed); ++i) {
            const auto *row = data + i * stride;
            try {
                out[i] = density ? detail::moments(detail::borrow_density(row, d, d), inner)
                                 : detail::moments(detail::borrow_state(row, d), inner);
            } catch (const std::invalid_argument &e) {
                throw std::invalid_argument("batch entry " + std::to_string(i) + ": " + e.what());
            }
        }
    });
    return out;
}
const char *borrow_note = "A NumPy array is read in place without a copy: a vector is a pure state "
                          "and a square matrix a density matrix. It must be complex128, C-contiguous "
                          "and aligned; other arrays raise TypeError.";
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
        [](ArrayArg a, unsigned threads) {
            return borrowed(a, [&](const auto &v) { return detail::moments(v, threads); });
        },
        "state"_a.noconvert(), "threads"_a = 1, borrow_note);

    nb::class_<SupportMoments>(m, "SupportMoments",
                               "Reusable sums over Pauli strings grouped by their exact site support.")
        .def_prop_ro("qubits", &SupportMoments::qubits, "Number of qubits in the input state.")
        .def("scan", &scan_support, "profiles"_a, "max_rows"_a = 2000000,
             "Return a float64 array of shape (settings, masks, 4) for terminal depolarization. "
             "Each profile supplies a probability per qubit. Columns are purity, fourth moment, "
             "SRE2 and witness2. max_rows limits settings times masks, including the empty mask. "
             "Split larger scans across calls to reuse the same table.")
        .def("region", &SupportMoments::region, "mask"_a, "probabilities"_a = std::vector<double>{},
             nb::call_guard<nb::gil_scoped_release>(),
             "Return one subsystem's moments. Bit i selects qubit i and mask zero selects the "
             "empty subsystem. Supply one terminal depolarization probability per input qubit "
             "or omit probabilities for no noise. Only submasks of mask are visited.")
        .def("moments", &SupportMoments::moments, "probabilities"_a = std::vector<double>{},
             nb::call_guard<nb::gil_scoped_release>(),
             "Return all reduced moments in mask order. Optionally apply independent terminal "
             "depolarization with probabilities in qubit order. The table remains unchanged.");

    m.def(
        "support_moments",
        [](const PyState &s, unsigned threads, std::size_t cap) {
            return read(s, [&](const State &v) { return support_moments(v, threads, cap); });
        },
        "state"_a, "threads"_a = 1, "max_elements"_a = default_support_limit,
        "Build a reusable support table in a single Pauli sweep. The total number of bins "
        "across workers cannot exceed max_elements. threads=0 selects a CPU budget.");
    m.def(
        "support_moments",
        [](const PyDensity &s, unsigned threads, std::size_t cap) {
            return read(s, [&](const Density &v) { return support_moments(v, threads, cap); });
        },
        "state"_a, "threads"_a = 1, "max_elements"_a = default_support_limit);
    m.def(
        "support_moments",
        [](ArrayArg a, unsigned threads, std::size_t cap) {
            return borrowed(a, [&](const auto &v) { return detail::support_moments(v, threads, cap); });
        },
        "state"_a.noconvert(), "threads"_a = 1, "max_elements"_a = default_support_limit, borrow_note);

    m.def(
        "subsystem_moments",
        [](const PyState &s, unsigned threads, std::size_t cap) {
            return read(s, [&](const State &v) { return subsystem_moments(v, threads, cap); });
        },
        "state"_a, "threads"_a = 1, "max_elements"_a = default_support_limit,
        "Return moments for all 2**n bitmasks, including the empty subsystem. Bit i selects "
        "qubit i. Weight spectra are empty. max_elements limits masks and total worker bins.");
    m.def(
        "subsystem_moments",
        [](const PyDensity &s, unsigned threads, std::size_t cap) {
            return read(s, [&](const Density &v) { return subsystem_moments(v, threads, cap); });
        },
        "state"_a, "threads"_a = 1, "max_elements"_a = default_support_limit);
    m.def(
        "subsystem_moments",
        [](ArrayArg a, unsigned threads, std::size_t cap) {
            return borrowed(
                a, [&](const auto &v) { return detail::support_moments(v, threads, cap).moments(); });
        },
        "state"_a.noconvert(), "threads"_a = 1, "max_elements"_a = default_support_limit, borrow_note);

    m.def(
        "fourth_moment",
        [](const PyState &s, unsigned threads) {
            return read(s, [&](const State &v) { return fourth_moment(v, threads); });
        },
        "state"_a, "threads"_a = 1, "Scalar 2^-N sum_P tr(rho P)^4, without the weight spectrum.");
    m.def(
        "fourth_moment",
        [](const PyDensity &r, unsigned threads) {
            return read(r, [&](const Density &v) { return fourth_moment(v, threads); });
        },
        "state"_a, "threads"_a = 1);
    m.def(
        "fourth_moment",
        [](ArrayArg a, unsigned threads) {
            return borrowed(a, [&](const auto &v) { return detail::fourth_moment(v, threads); });
        },
        "state"_a.noconvert(), "threads"_a = 1, borrow_note);

    m.def("batch_moments", &batch_moments, "array"_a.noconvert(), "kind"_a = "state", "threads"_a = 0,
          "Exact moments in input order. Use kind='state' for (batch, D) and kind='density' "
          "for (batch, D, D). The aligned, C-contiguous complex128 array is borrowed without "
          "copies. Do not modify it until the call returns. Threads limit total worker count.");
    m.def("terminal_depolarization", &terminal_depolarization, "moments"_a, "p"_a,
          "Rescale both Pauli spectra after independent, equal-strength local depolarization "
          "on all qubits at the end of a circuit. Use dense moments as input.");

    m.def(
        "reference_moments",
        [](const PyState &s) { return read(s, [](const State &v) { return reference_moments(v); }); },
        "state"_a, "Pauli-by-Pauli reference of moments(), for checks on small registers.");
    m.def(
        "reference_moments",
        [](const PyDensity &r) {
            return read(r, [](const Density &v) { return reference_moments(v); });
        },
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
        "state"_a, "draws"_a, "seed"_a,
        "Estimate the fourth Pauli moment by sampling blocks with a reproducible seed.");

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
        "state"_a, "max_paulis"_a = bell_cap,
        "Evaluate the purity-corrected Bell diagnostic for a mixed state.");
    m.def(
        "mixed_bell_magic",
        [](const PyPauliDensity &r, std::size_t max_paulis) {
            return read(r, [&](const PauliDensity &v) { return mixed_bell_magic(v, max_paulis); });
        },
        "state"_a, "max_paulis"_a = bell_cap,
        "Evaluate the purity-corrected Bell diagnostic for a mixed state.");
    m.def(
        "robustness",
        [](const PyDensity &r) { return read(r, [](const Density &v) { return robustness(v); }); },
        "state"_a,
        "Exact robustness of magic for one to three qubits; larger registers raise ValueError.");
    m.def(
        "charge_asymmetry",
        [](const PyDensity &r) {
            return read(r, [](const Density &v) { return charge_asymmetry(v); });
        },
        "subsystem"_a, "Compute the change in second Renyi entropy under charge dephasing in nats.");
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
        "state"_a, "candidates"_a, "rounds"_a = 5,
        "Benchmark candidate worker counts on this input and return their median times.");
    m.def(
        "tune_threads",
        [](const PyDensity &r, std::vector<unsigned> candidates, unsigned rounds) {
            return read(r, [&](const Density &v) { return tune_threads(v, candidates, rounds); });
        },
        "state"_a, "candidates"_a, "rounds"_a = 5,
        "Benchmark candidate worker counts on this input and return their median times.");
}
} // namespace magicq::python
