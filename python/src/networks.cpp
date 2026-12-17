// Matrix-product states and operators, Hamiltonian MPOs and DMRG.
#include "common.hpp"
#include "core/views.hpp"
#include <array>
#include <nanobind/stl/complex.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

namespace magicq::python {
using namespace nb::literals;

namespace {
// Site tensors cross the boundary as complex arrays of shape (left, physical, right), the
// C order of SiteTensor::data. Both directions copy.
std::vector<SiteTensor> copy_tensors(const std::vector<TensorIn> &arrays) {
    std::vector<SiteTensor> sites;
    sites.reserve(arrays.size());
    for (const auto &a : arrays)
        sites.push_back(SiteTensor{a.shape(0), a.shape(1), a.shape(2), copy_tensor(a)});
    return sites;
}
// A std::vector rather than nb::list, so that the stub types the result as a list of arrays.
std::vector<nb::ndarray<nb::numpy, Complex>> tensor_arrays(const std::vector<SiteTensor> &sites) {
    std::vector<nb::ndarray<nb::numpy, Complex>> out;
    out.reserve(sites.size());
    for (const auto &s : sites) {
        const std::vector<std::size_t> shape{s.left, s.physical, s.right};
        out.push_back(numpy_array(s.data, shape));
    }
    return out;
}
// Pack columns before crossing into Python. The native row vector can be
// released before allocating the interval labels or the filtered witness.
// numpy_array attaches a capsule to the moved vector after read restores the GIL.
template <bool Projection>
nb::ndarray<nb::numpy, double> interval_columns(const PyMPO &p, unsigned max_length,
                                                std::size_t max_elements, unsigned start,
                                                unsigned stop) {
    constexpr std::size_t fields = Projection ? 2 : 3;
    auto columns = read(p, [&](const MPO &v) {
        const auto rows = [&] {
            if constexpr (Projection)
                return v.interval_projection(max_length, max_elements, start, stop);
            else
                return v.interval_moments(max_length, max_elements, start, stop);
        }();
        const auto n = rows.size();
        std::vector<double> out(fields * n);
        if (!n)
            out.reserve(1); // Provide a valid buffer address for an empty array.
        for (std::size_t i = 0; i < n; ++i) {
            if constexpr (Projection) {
                out[i] = rows[i].first;
                out[n + i] = rows[i].second;
            } else {
                out[i] = rows[i].purity;
                out[n + i] = rows[i].fourth_moment;
                out[2 * n + i] = rows[i].witness2;
            }
        }
        return out;
    });
    const std::array<std::size_t, 2> shape{fields, columns.size() / fields};
    return numpy_array(std::move(columns), shape);
}

struct PyGroundState {
    PyMPS state;
    std::vector<double> sweep_energies;
    double max_local_residual;
    double last_discarded_weight_sum;
    bool sweep_converged;
};
constexpr std::size_t replica_cap = 2000000;
struct PyTimeEvolution {
    PyMPS state;
    std::vector<double> times;
    std::vector<double> energies;
    double discarded_weight_sum;
    std::size_t largest_bond;
};
PyTimeEvolution wrap(TimeEvolution e) {
    return PyTimeEvolution{PyMPS(std::move(e.state)), std::move(e.times), std::move(e.energies),
                           e.discarded_weight_sum, e.largest_bond};
}
// PEPS site tensors cross the boundary as complex arrays of shape (up, left, down, right, 2).
using PepsIn = nb::ndarray<const Complex, nb::ndim<5>, nb::c_contig, nb::device::cpu>;
} // namespace

void bind_networks(nb::module_ &m) {
    // ---- MPS ----------------------------------------------------------------------------------
    nb::class_<PyMPS> mps(m, "MPS",
                          "Matrix-product state of an open qubit chain. Site tensors have shape "
                          "(left, 2, right); site 0 is the leftmost.");
    mps.def(
           "__init__",
           [](PyMPS *p, const std::vector<TensorIn> &tensors) {
               auto sites = copy_tensors(tensors);
               new (p) PyMPS(without_gil([&] { return MPS(std::move(sites)); }));
           },
           "tensors"_a, "Copy site tensors into a new MPS.")
        .def_static(
            "product", [](const std::string &bits) { return PyMPS(MPS::product(bits)); }, "bits"_a,
            "Computational product state; the first character is site 0.")
        .def_static(
            "from_state",
            [](const PyState &psi, Truncation truncation) {
                return read(psi, [&](const State &v) { return PyMPS(MPS::from_state(v, truncation)); });
            },
            "psi"_a, "truncation"_a = Truncation{0, 0}, "Factor a dense pure state into an open chain.")
        .def(
            "qubits",
            [](const PyMPS &p) {
                Reading<PyMPS> access(p); // the site count is the size of the vector apply() replaces
                return p.value.qubits();
            },
            "Return the number of qubits.")
        .def(
            "tensors",
            [](const PyMPS &p) {
                Reading<PyMPS> access(p);
                return tensor_arrays(p.value.tensors());
            },
            "NumPy copies of the site tensors.")
        .def(
            "state",
            [](const PyMPS &p) { return read(p, [](const MPS &v) { return PyState(v.state()); }); },
            "The dense state vector.")
        .def(
            "reduced",
            [](const PyMPS &p, const std::vector<unsigned> &keep) {
                return read(p, [&](const MPS &v) { return PyDensity(v.reduced(keep)); });
            },
            "keep"_a, "Dense reduced density matrix of the listed sites.")
        .def(
            "schmidt_probabilities",
            [](const PyMPS &p, unsigned prefix) {
                return read(p, [&](const MPS &v) { return v.schmidt_probabilities(prefix); });
            },
            "prefix"_a, "Return squared Schmidt coefficients across the chosen cut.")
        .def(
            "entanglement_entropy",
            [](const PyMPS &p, unsigned prefix) {
                return read(p, [&](const MPS &v) { return v.entanglement_entropy(prefix); });
            },
            "prefix"_a, "Von Neumann entropy in bits across the cut after `prefix` sites.")
        .def(
            "apply",
            [](PyMPS &p, const PyCircuit &circuit, Truncation truncation) {
                Reading<PyCircuit> reading(circuit);
                Writing<PyMPS> writing(p);
                nb::gil_scoped_release unlocked;
                return p.value.apply(circuit.value, truncation);
            },
            "circuit"_a, "truncation"_a = Truncation{},
            "Apply a circuit in place and return bond truncation diagnostics.")
        .def(
            "sample_paulis",
            [](const PyMPS &p, std::size_t samples, std::uint64_t seed) {
                return read(p, [&](const MPS &v) { return v.sample_paulis(samples, seed); });
            },
            "samples"_a, "seed"_a,
            "Sample Pauli words with probabilities proportional to squared expectations.")
        .def(
            "sample_sre1",
            [](const PyMPS &p, std::size_t samples, std::uint64_t seed) {
                return read(p, [&](const MPS &v) { return v.sample_sre1(samples, seed); });
            },
            "samples"_a, "seed"_a, "Estimate the order-one stabilizer entropy by Pauli sampling.")
        .def(
            "sample_sre2",
            [](const PyMPS &p, std::size_t samples, std::uint64_t seed) {
                return read(p, [&](const MPS &v) { return v.sample_sre2(samples, seed); });
            },
            "samples"_a, "seed"_a, "Sampled SRE2 in bits with a Hoeffding interval.")
        .def(
            "bell_magic",
            [](const PyMPS &p, std::size_t samples, std::uint64_t seed) {
                return read(p, [&](const MPS &v) { return v.bell_magic(samples, seed); });
            },
            "samples"_a, "seed"_a, "Estimate Bell magic by sampling the chain.")
        .def("__repr__", [](const PyMPS &p) {
            Reading<PyMPS> access(p);
            return "<magicq.MPS qubits=" + std::to_string(p.value.qubits()) + ">";
        });
    auto copy_mps = [](const PyMPS &p) { return read(p, [](const MPS &v) { return PyMPS(v); }); };
    mps.def("copy", copy_mps, "Return an independent copy of the tensors.")
        .def("__copy__", copy_mps)
        .def("__deepcopy__", [copy_mps](const PyMPS &p, nb::handle) { return copy_mps(p); }, "memo"_a);

    // ---- MPO ----------------------------------------------------------------------------------
    nb::class_<PyMPO> mpo(m, "MPO",
                          "Matrix-product density operator of an open qubit chain. Site tensors "
                          "have shape (left, 4, right) with physical index ket + 2 * bra.");
    mpo.def(
           "__init__",
           [](PyMPO *p, const std::vector<TensorIn> &tensors) {
               auto sites = copy_tensors(tensors);
               new (p) PyMPO(without_gil([&] { return MPO(std::move(sites)); }));
           },
           "tensors"_a, "Copy site tensors; positivity is checked where MagicQ can check it.")
        .def_static(
            "from_verified_tensors",
            [](const std::vector<TensorIn> &tensors) {
                auto sites = copy_tensors(tensors);
                return PyMPO(without_gil([&] { return MPO::from_verified_tensors(std::move(sites)); }));
            },
            "tensors"_a, "Copy site tensors whose positivity the caller certifies.")
        .def_static(
            "pure",
            [](const PyMPS &psi) {
                return read(psi, [](const MPS &v) { return PyMPO(MPO::pure(v)); });
            },
            "psi"_a, "Form the rank-one projector of a pure state.")
        .def_static(
            "mixture",
            [](const std::vector<double> &probabilities, nb::typed<nb::sequence, PyMPS> states) {
                auto copies = copy_values<PyMPS>(states, "mixture() needs MPS objects");
                nb::gil_scoped_release unlocked;
                return PyMPO(MPO::mixture(probabilities, copies));
            },
            "probabilities"_a, "states"_a, "Construct a statistical mixture with the supplied weights.")
        .def_static(
            "product",
            [](nb::typed<nb::sequence, PyDensity> sites) {
                auto copies = copy_values<PyDensity>(sites, "product() needs Density objects");
                nb::gil_scoped_release unlocked;
                return PyMPO(MPO::product(copies));
            },
            "single_site"_a, "Product of one-qubit density matrices, site 0 first.")
        .def_static(
            "from_density",
            [](const PyDensity &rho, Truncation truncation) {
                return read(rho,
                            [&](const Density &v) { return PyMPO(MPO::from_density(v, truncation)); });
            },
            "rho"_a, "truncation"_a = Truncation{0, 0},
            "Factor a dense density matrix into an open chain.")
        .def(
            "qubits",
            [](const PyMPO &p) {
                Reading<PyMPO> access(p); // the site count is the size of the vector apply() replaces
                return p.value.qubits();
            },
            "Return the number of qubits.")
        .def(
            "tensors",
            [](const PyMPO &p) {
                Reading<PyMPO> access(p);
                return tensor_arrays(p.value.tensors());
            },
            "NumPy copies of the site tensors.")
        .def(
            "reduced",
            [](const PyMPO &p, const std::vector<unsigned> &keep) {
                return read(p, [&](const MPO &v) { return PyDensity(v.reduced(keep)); });
            },
            "keep"_a, "Dense reduced density matrix of the listed sites.")
        .def(
            "depolarize",
            [](PyMPO &p, unsigned site, double probability) {
                write(p, [&](MPO &v) { v.depolarize(site, probability); });
            },
            "site"_a, "probability"_a, "Apply a local depolarizing channel in place.")
        .def(
            "dephase",
            [](PyMPO &p, unsigned site, double probability) {
                write(p, [&](MPO &v) { v.dephase(site, probability); });
            },
            "site"_a, "probability"_a, "Apply local dephasing in the computational basis in place.")
        .def(
            "amplitude_damp",
            [](PyMPO &p, unsigned site, double probability) {
                write(p, [&](MPO &v) { v.amplitude_damp(site, probability); });
            },
            "site"_a, "probability"_a, "Apply the amplitude damping channel to one site in place.")
        .def(
            "apply_kraus",
            [](PyMPO &p, unsigned site, const std::vector<MatrixIn> &operators) {
                auto ops = copy_operators(operators);
                write(p, [&](MPO &v) { v.apply_kraus(site, ops); });
            },
            "site"_a, "operators"_a, "Apply a list of local Kraus operators in place.")
        .def(
            "apply",
            [](PyMPO &p, const PyCircuit &circuit, Truncation truncation) {
                Reading<PyCircuit> reading(circuit);
                Writing<PyMPO> writing(p);
                nb::gil_scoped_release unlocked;
                return p.value.apply(circuit.value, truncation);
            },
            "circuit"_a, "truncation"_a = Truncation{0, 0},
            "Apply a circuit in place and return bond truncation diagnostics.")
        .def(
            "replica_moments",
            [](const PyMPO &p, std::size_t max_elements) {
                return read(p, [&](const MPO &v) { return v.replica_moments(max_elements); });
            },
            "max_elements"_a = replica_cap,
            "Exact Pauli moments and W2 of the whole chain by integer-replica contraction.")
        .def(
            "prefix_moments",
            [](const PyMPO &p, unsigned count, std::size_t max_elements) {
                return read(p, [&](const MPO &v) { return v.prefix_moments(count, max_elements); });
            },
            "count"_a = 0, "max_elements"_a = replica_cap,
            "Exact moments of the left blocks of 1..count sites (0 = all) in one sweep.")
        .def(
            "interval_moments",
            [](const PyMPO &p, unsigned max_length, std::size_t max_elements, unsigned start,
               unsigned stop) {
                return read(p, [&](const MPO &v) {
                    return v.interval_moments(max_length, max_elements, start, stop);
                });
            },
            "max_length"_a = 0, "max_elements"_a = replica_cap, "start"_a = 0, "stop"_a = 0,
            "Moments of all nonempty intervals up to max_length, ordered by left endpoint then "
            "length. The left endpoint lies in [start, stop). Zero stop or max_length means the "
            "chain length. max_elements bounds each workspace and the number of returned rows.")
        .def(
            "interval_projection",
            [](const PyMPO &p, unsigned max_length, std::size_t max_elements, unsigned start,
               unsigned stop) {
                return read(p, [&](const MPO &v) {
                    return v.interval_projection(max_length, max_elements, start, stop);
                });
            },
            "max_length"_a = 0, "max_elements"_a = replica_cap, "start"_a = 0, "stop"_a = 0,
            "Return (success probability, unnormalized margin) in interval_moments order. "
            "Project each block onto its all-zero and all-one strings and decode to one qubit. "
            "A positive margin above numerical error certifies magic. Nonpositive is inconclusive.")
        .def(
            "sample_witness2",
            [](const PyMPO &p, std::size_t samples, std::uint64_t seed, unsigned prefix) {
                return read(p, [&](const MPO &v) { return v.sample_witness2(samples, seed, prefix); });
            },
            "samples"_a, "seed"_a, "prefix"_a = 0,
            "Sampled W2 of the chain or of its left block of `prefix` sites (0 = all).")
        .def(
            "prefix_charge_asymmetry",
            [](const PyMPO &p, unsigned count, std::size_t max_elements) {
                return read(
                    p, [&](const MPO &v) { return v.prefix_charge_asymmetry(count, max_elements); });
            },
            "count"_a = 0, "max_elements"_a = replica_cap,
            "Compute charge asymmetry for successive left blocks.")
        .def("__repr__", [](const PyMPO &p) {
            Reading<PyMPO> access(p);
            return "<magicq.MPO qubits=" + std::to_string(p.value.qubits()) + ">";
        });
    auto copy_mpo = [](const PyMPO &p) { return read(p, [](const MPO &v) { return PyMPO(v); }); };
    mpo.def("copy", copy_mpo, "Return an independent copy of the tensors.")
        .def("__copy__", copy_mpo)
        .def("__deepcopy__", [copy_mpo](const PyMPO &p, nb::handle) { return copy_mpo(p); }, "memo"_a);

    // Implementation details of magicq.regions. Keep MPO.interval_* returning
    // lists for users of the native API.
    m.def("_mpo_interval_moments", &interval_columns<false>, "state"_a, "max_length"_a,
          "max_elements"_a, "start"_a, "stop"_a);
    m.def("_mpo_interval_projection", &interval_columns<true>, "state"_a, "max_length"_a,
          "max_elements"_a, "start"_a, "stop"_a);
    // Empty dense queries still validate a borrowed input without a Pauli sweep.
    m.def(
        "_validate_region_array",
        [](const nb::ndarray<const Complex, nb::c_contig, nb::device::cpu> &a) {
            require_aligned(a.data());
            const auto ndim = a.ndim();
            if (ndim != 1 && ndim != 2)
                throw nb::type_error("expected a state vector or density matrix");
            const auto *data = a.data();
            const auto rows = a.shape(0), cols = ndim == 2 ? a.shape(1) : 0;
            nb::gil_scoped_release unlocked;
            if (ndim == 1)
                detail::borrow_state(data, rows);
            else
                detail::borrow_density(data, rows, cols);
        },
        "state"_a.noconvert());

    // ---- Hamiltonians and DMRG ----------------------------------------------------------------
    // OperatorMPO has no mutating method, so it needs no guard.
    nb::class_<OperatorMPO>(m, "OperatorMPO",
                            "Immutable operator MPO. Site tensors have shape (left, 4, right) "
                            "with physical index row + 2 * column.")
        .def(
            "__init__",
            [](OperatorMPO *o, const std::vector<TensorIn> &tensors) {
                new (o) OperatorMPO(copy_tensors(tensors));
            },
            "tensors"_a)
        .def_static("xxz", &OperatorMPO::xxz, "n"_a, "delta"_a = 1.0, "exchange"_a = 1.0,
                    "Build a spin-chain XXZ Hamiltonian.")
        .def_static(
            "ising",
            [](unsigned sites, double field, double exchange, bool periodic,
               std::optional<double> parity_bias) {
                return parity_bias ? OperatorMPO::ising(sites, field, exchange, periodic, *parity_bias)
                                   : OperatorMPO::ising(sites, field, exchange, periodic);
            },
            "sites"_a, "field"_a, "exchange"_a = 1.0, "periodic"_a = false,
            "parity_bias"_a = nb::none(),
            "H = -exchange sum X_i X_j - field sum Z_i, optionally - parity_bias prod_i Z_i.")
        .def_static("pauli_sum", &OperatorMPO::pauli_sum, "terms"_a)
        .def_static(
            "pauli_sum",
            [](const std::vector<std::pair<double, std::string>> &terms) {
                std::vector<PauliTerm> list;
                list.reserve(terms.size());
                for (const auto &[coefficient, word] : terms)
                    list.push_back({coefficient, word});
                return OperatorMPO::pauli_sum(list);
            },
            "terms"_a, "Terms as (coefficient, word) pairs, site 0 first in each word.")
        .def("qubits", &OperatorMPO::qubits, "Return the number of qubits.")
        .def(
            "tensors", [](const OperatorMPO &o) { return tensor_arrays(o.tensors()); },
            "Return copies of the local operator tensors.")
        .def(
            "expectation",
            [](const OperatorMPO &o, const PyMPS &psi) {
                return read(psi, [&](const MPS &v) { return o.expectation(v); });
            },
            "state"_a, "Contract the operator with the supplied matrix product state.");

    nb::class_<PyGroundState>(m, "GroundState", "Optimized MPS and convergence history from DMRG.")
        .def_ro("state", &PyGroundState::state, nb::rv_policy::reference_internal,
                "The ground-state MPS.")
        .def_ro("sweep_energies", &PyGroundState::sweep_energies, "Energy history in sweep order.")
        .def_ro("max_local_residual", &PyGroundState::max_local_residual,
                "Maximum recorded local eigensolver residual.")
        .def_ro("last_discarded_weight_sum", &PyGroundState::last_discarded_weight_sum,
                "Sum of local discarded weights in the final sweep.")
        .def_ro("sweep_converged", &PyGroundState::sweep_converged,
                "Whether the sweep stopping criterion was met.");
    m.def(
        "dmrg",
        [](const OperatorMPO &hamiltonian, const PyMPS &initial, DmrgOptions options) {
            // `options` is a by-value snapshot taken while the GIL is held.
            GroundState g = read(initial, [&](const MPS &v) { return dmrg(hamiltonian, v, options); });
            return PyGroundState{PyMPS(std::move(g.state)), std::move(g.sweep_energies),
                                 g.max_local_residual, g.last_discarded_weight_sum, g.sweep_converged};
        },
        "hamiltonian"_a, "initial"_a, "options"_a = DmrgOptions{},
        "Two-site DMRG ground state of a Hermitian operator MPO.");

    // ---- Real-time evolution ------------------------------------------------------------------
    const TdvpOptions tdvp_defaults;
    nb::class_<TdvpOptions>(m, "TdvpOptions", "Krylov and bond controls for two-site time evolution.")
        .def(
            "__init__",
            [](TdvpOptions *o, unsigned krylov_dimension, double tolerance, Truncation truncation) {
                new (o) TdvpOptions{krylov_dimension, tolerance, truncation};
            },
            "krylov_dimension"_a = tdvp_defaults.krylov_dimension,
            "tolerance"_a = tdvp_defaults.tolerance, "truncation"_a = tdvp_defaults.truncation)
        .def_rw("krylov_dimension", &TdvpOptions::krylov_dimension,
                "Maximum size of the local Krylov subspace.")
        .def_rw("tolerance", &TdvpOptions::tolerance,
                "Local Krylov error estimate per unit-norm exponential.")
        .def_rw("truncation", &TdvpOptions::truncation,
                "Bond dimension and discarded-weight controls.");
    nb::class_<PyTimeEvolution>(m, "TimeEvolution",
                                "Result of tebd_xxz or tdvp. times and energies start at t = 0.")
        .def_ro("state", &PyTimeEvolution::state, nb::rv_policy::reference_internal, "The evolved MPS.")
        .def_ro("times", &PyTimeEvolution::times,
                "Sample times corresponding to the recorded evolution.")
        .def_ro("energies", &PyTimeEvolution::energies,
                "<H> after each step: a conservation diagnostic, not an error bound.")
        .def_ro("discarded_weight_sum", &PyTimeEvolution::discarded_weight_sum,
                "Sum over local truncations, not a global error bound.")
        .def_ro("largest_bond", &PyTimeEvolution::largest_bond,
                "Largest bond dimension reported by the contraction or evolution.");
    m.def(
        "tebd_xxz",
        [](const PyMPS &initial, double dt, unsigned steps, double delta, double exchange,
           Truncation truncation) {
            return wrap(read(initial, [&](const MPS &v) {
                return tebd_xxz(v, dt, steps, delta, exchange, truncation);
            }));
        },
        "initial"_a, "dt"_a, "steps"_a, "delta"_a = 1.0, "exchange"_a = 1.0,
        "truncation"_a = Truncation{64, 1e-12},
        "Second-order TEBD of the open XXZ chain: `steps` applications of xxz_step(n, dt). "
        "The input MPS is not modified.");
    m.def(
        "tdvp",
        [](const OperatorMPO &hamiltonian, const PyMPS &initial, double dt, unsigned steps,
           TdvpOptions options) {
            return wrap(
                read(initial, [&](const MPS &v) { return tdvp(hamiltonian, v, dt, steps, options); }));
        },
        "hamiltonian"_a, "initial"_a, "dt"_a, "steps"_a, "options"_a = TdvpOptions{},
        "Two-site projector-splitting TDVP, second order in dt, of a Hermitian operator MPO. "
        "The input MPS is not modified.");

    // ---- PEPS -----------------------------------------------------------------------------------
    // PEPS has no mutating method, so it needs no guard.
    nb::class_<BoundaryEstimate>(m, "BoundaryEstimate",
                                 "Compressed PEPS boundary result and truncation diagnostics.")
        .def_ro("value", &BoundaryEstimate::value, "Estimate obtained from the compressed boundary.")
        .def_ro("discarded_weight_sum", &BoundaryEstimate::discarded_weight_sum,
                "Sum of local discarded weights, which need not bound the observable error.")
        .def_ro("largest_bond", &BoundaryEstimate::largest_bond,
                "Largest bond dimension reported by the contraction or evolution.");
    nb::class_<PEPS>(m, "PEPS",
                     "Finite open-boundary qubit PEPS on a rows x cols grid with exact boundary "
                     "contraction for small grids. Site (r, c) is index r * cols + c. Tensors "
                     "have shape (up, left, down, right, 2). Contractions raise ValueError "
                     "before allocating if a tensor would exceed max_elements entries.")
        .def(
            "__init__",
            [](PEPS *p, unsigned rows, unsigned cols, const std::vector<PepsIn> &tensors) {
                std::vector<PepsTensor> sites;
                sites.reserve(tensors.size());
                for (const auto &a : tensors) {
                    PepsTensor t{a.shape(0), a.shape(1), a.shape(2), a.shape(3), a.shape(4), {}};
                    t.data = copy_elements(a.data(), a.size());
                    sites.push_back(std::move(t));
                }
                new (p) PEPS(without_gil([&] { return PEPS(rows, cols, std::move(sites)); }));
            },
            "rows"_a, "cols"_a, "tensors"_a, "Copy row-major site tensors into a new PEPS.")
        .def_static("product", &PEPS::product, "rows"_a, "cols"_a, "bits"_a,
                    "Computational product state; character r * cols + c is site (r, c).")
        .def("rows", &PEPS::rows, "Number of lattice rows.")
        .def("cols", &PEPS::cols, "Number of lattice columns.")
        .def("qubits", &PEPS::qubits, "Return the number of qubits.")
        .def(
            "tensors",
            [](const PEPS &p) {
                std::vector<nb::ndarray<nb::numpy, Complex>> out;
                for (const auto &t : p.tensors()) {
                    const std::vector<std::size_t> shape{t.up, t.left, t.down, t.right, t.physical};
                    out.push_back(numpy_array(t.data, shape));
                }
                return out;
            },
            "NumPy copies of the site tensors.")
        .def(
            "reduced",
            [](const PEPS &p, const std::vector<unsigned> &keep, std::size_t limit) {
                return PyDensity(without_gil([&] { return p.reduced(keep, limit); }));
            },
            "keep"_a, "max_elements"_a = PEPS::default_workspace,
            "Exact density of one to four sites in the given order. The first site is the low bit.")
        .def("boundary_u1", &PEPS::boundary_u1, "word"_a, "down"_a, "right"_a, "max_entries"_a = 100000,
             nb::call_guard<nb::gil_scoped_release>(),
             "Exact sparse I/Z contraction. Supply integer charges for each outgoing leg.")
        .def("boundary_pauli", &PEPS::boundary_pauli, "word"_a, "max_bond"_a, "cutoff"_a = 1e-12,
             "max_elements"_a = PEPS::default_workspace, nb::call_guard<nb::gil_scoped_release>(),
             "Approximate Pauli expectation. Compare multiple bond caps to check convergence.")
        .def("workspace", &PEPS::workspace, "double_layer"_a = true,
             "Largest tensor (complex entries) of a norm/expectation (double layer) or "
             "amplitude (single layer) contraction.")
        .def("amplitude", &PEPS::amplitude, "bits"_a, "max_elements"_a = PEPS::default_workspace,
             nb::call_guard<nb::gil_scoped_release>(), "Unnormalized amplitude <bits|psi>.")
        .def("norm_squared", &PEPS::norm_squared, "max_elements"_a = PEPS::default_workspace,
             nb::call_guard<nb::gil_scoped_release>(),
             "Contract the squared norm within the workspace limit.")
        .def(
            "expectation",
            [](const PEPS &p, const std::vector<unsigned> &sites,
               const std::vector<MatrixIn> &operators, std::size_t max_elements) {
                std::vector<Amplitudes> ops;
                ops.reserve(operators.size());
                for (const auto &o : operators)
                    ops.push_back(copy_square(o, "one-qubit operator"));
                return without_gil([&] { return p.expectation(sites, ops, max_elements); });
            },
            "sites"_a, "operators"_a, "max_elements"_a = PEPS::default_workspace,
            "Normalized <prod_k O_k> for 2 x 2 operators on distinct sites.")
        .def("pauli_expectation", &PEPS::pauli_expectation, "word"_a,
             "max_elements"_a = PEPS::default_workspace, nb::call_guard<nb::gil_scoped_release>(),
             "Normalized expectation of a Pauli word, one letter per site.")
        .def(
            "state",
            [](const PEPS &p, std::size_t max_elements) {
                return PyState(without_gil([&] { return p.state(max_elements); }));
            },
            "max_elements"_a = PEPS::default_workspace, "Normalized dense state (at most 16 qubits).")
        .def("__repr__", [](const PEPS &p) {
            return "<magicq.PEPS rows=" + std::to_string(p.rows()) +
                   " cols=" + std::to_string(p.cols()) + ">";
        });
    m.def(
        "dmrg_u1",
        [](const std::string &bits, double delta, double exchange, DmrgOptions o) {
            auto g = without_gil([&] { return dmrg_u1(bits, delta, exchange, o); });
            return PyGroundState{PyMPS(std::move(g.state)), std::move(g.sweep_energies),
                                 g.max_local_residual, g.last_discarded_weight_sum, g.sweep_converged};
        },
        "bits"_a, "delta"_a = 1., "exchange"_a = 1., "options"_a = DmrgOptions{},
        "Two-site XXZ DMRG in the fixed occupation sector selected by the product seed.");
    m.def(
        "tdvp_u1",
        [](const std::string &bits, double dt, unsigned steps, double delta, double exchange,
           TdvpOptions o) {
            return wrap(without_gil([&] { return tdvp_u1(bits, dt, steps, delta, exchange, o); }));
        },
        "bits"_a, "dt"_a, "steps"_a, "delta"_a = 1., "exchange"_a = 1., "options"_a = TdvpOptions{},
        "Charge-projected two-site TDVP for open XXZ chains.");
    struct Result {
        PyMPS state;
        double loss;
        size_t peak, sector, parts;
    };
    nb::class_<Result>(m, "ChargeEvolution", "Charge-resolved evolution diagnostics and final MPS.")
        .def_ro("state", &Result::state, nb::rv_policy::reference_internal,
                "Final MPS in the ordinary dense representation.")
        .def_ro("largest_bond", &Result::peak, "Maximum total bond dimension during evolution.")
        .def_ro("largest_sector", &Result::sector,
                "Largest retained dimension of a single charge block.")
        .def_ro("max_sectors", &Result::parts, "Maximum number of sectors on one bond.")
        .def_ro("discarded_weight_sum", &Result::loss,
                "Sum of discarded fractions over all gate updates.");
    m.def(
        "tebd_u1",
        [](const std::string &bits, double dt, unsigned steps, double delta, double exchange,
           Truncation tr) {
            auto r = without_gil([&] { return tebd_u1(bits, dt, steps, delta, exchange, tr); });
            return Result{PyMPS(std::move(r.state)), r.discarded_weight_sum, r.largest_bond,
                          r.largest_sector, r.max_sectors};
        },
        "bits"_a, "dt"_a, "steps"_a, "delta"_a = 1., "exchange"_a = 1.,
        "truncation"_a = Truncation{128, 1e-12},
        "Charge-blocked XXZ evolution from a binary product state, with a global bond cap.");
    nb::class_<CornerResult>(m, "CornerResult",
                             "Infinite-lattice local observables and convergence diagnostics.")
        .def_ro("x", &CornerResult::x, "Local Pauli X expectation.")
        .def_ro("z", &CornerResult::z, "Local Pauli Z expectation.")
        .def_ro("iterations", &CornerResult::iterations, "Number of growth steps performed.")
        .def_ro("residual", &CornerResult::residual,
                "Maximum change across the normalized corner spectrum and the two observables.")
        .def_ro("kept", &CornerResult::kept, "Final environment dimension after rank truncation.")
        .def_ro("converged", &CornerResult::converged,
                "Whether the residual met the requested tolerance after at least three steps.");
    nb::class_<IPEPS>(m, "IPEPS", "One real C4v-symmetric tensor on an infinite square lattice.")
        .def(
            "__init__",
            [](IPEPS *p, const PepsIn &a) {
                new (p) IPEPS(PepsTensor{a.shape(0), a.shape(1), a.shape(2), a.shape(3), a.shape(4),
                                         copy_elements(a.data(), a.size())});
            },
            "tensor"_a)
        .def_static("ising", &IPEPS::ising, "coupling"_a, "field"_a = 0.,
                    "Coherent square-root Ising weights, with dimensionless coupling and field.")
        .def("ctmrg", &IPEPS::ctmrg, "chi"_a = 32, "iterations"_a = 100, "tolerance"_a = 1e-9,
             nb::call_guard<nb::gil_scoped_release>(),
             "Estimate local X and Z with a symmetric corner environment.");
    nb::class_<GridEvolution>(m, "GridEvolution", "Finite PEPS after local bond truncation.")
        .def_ro("state", &GridEvolution::state, nb::rv_policy::reference_internal,
                "Finite PEPS after the final layer.")
        .def_ro("largest_bond", &GridEvolution::largest_bond,
                "Largest PEPS bond encountered, including the input.")
        .def_ro("discarded_weight_sum", &GridEvolution::discarded_weight_sum,
                "Gauge-dependent sum of local discarded fractions. This does not bound global error.");
    m.def("tebd_2d", &tebd_2d, "initial"_a, "dt"_a, "steps"_a, "max_bond"_a = 4, "delta"_a = 1.,
          "cutoff"_a = 1e-12, nb::call_guard<nb::gil_scoped_release>(),
          "Real-time XXZ on a finite square lattice with local QR/SVD bond updates.");
}
} // namespace magicq::python
