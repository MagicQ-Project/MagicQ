// Matrix-product states and operators, Hamiltonian MPOs and DMRG.
#include "common.hpp"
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
struct PyGroundState {
    PyMPS state;
    std::vector<double> sweep_energies;
    double max_local_residual;
    double last_discarded_weight_sum;
    bool sweep_converged;
};
constexpr std::size_t replica_cap = 2000000;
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
        .def_static("product", [](const std::string &bits) { return PyMPS(MPS::product(bits)); },
                    "bits"_a, "Computational product state; the first character is site 0.")
        .def_static(
            "from_state",
            [](const PyState &psi, Truncation truncation) {
                return read(psi, [&](const State &v) { return PyMPS(MPS::from_state(v, truncation)); });
            },
            "psi"_a, "truncation"_a = Truncation{0, 0})
        .def("qubits", [](const PyMPS &p) {
            Reading<PyMPS> access(p); // the site count is the size of the vector apply() replaces
            return p.value.qubits();
        })
        .def("tensors", [](const PyMPS &p) {
            Reading<PyMPS> access(p);
            return tensor_arrays(p.value.tensors());
        }, "NumPy copies of the site tensors.")
        .def("state", [](const PyMPS &p) { return read(p, [](const MPS &v) { return PyState(v.state()); }); },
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
            "prefix"_a)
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
            "circuit"_a, "truncation"_a = Truncation{})
        .def(
            "sample_paulis",
            [](const PyMPS &p, std::size_t samples, std::uint64_t seed) {
                return read(p, [&](const MPS &v) { return v.sample_paulis(samples, seed); });
            },
            "samples"_a, "seed"_a)
        .def(
            "sample_sre1",
            [](const PyMPS &p, std::size_t samples, std::uint64_t seed) {
                return read(p, [&](const MPS &v) { return v.sample_sre1(samples, seed); });
            },
            "samples"_a, "seed"_a)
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
            "samples"_a, "seed"_a)
        .def("__repr__", [](const PyMPS &p) {
            Reading<PyMPS> access(p);
            return "<magicq.MPS qubits=" + std::to_string(p.value.qubits()) + ">";
        });
    auto copy_mps = [](const PyMPS &p) { return read(p, [](const MPS &v) { return PyMPS(v); }); };
    mps.def("copy", copy_mps).def("__copy__", copy_mps).def(
        "__deepcopy__", [copy_mps](const PyMPS &p, nb::handle) { return copy_mps(p); }, "memo"_a);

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
        .def_static("pure", [](const PyMPS &psi) {
            return read(psi, [](const MPS &v) { return PyMPO(MPO::pure(v)); });
        }, "psi"_a)
        .def_static(
            "mixture",
            [](const std::vector<double> &probabilities, const std::vector<const PyMPS *> &states) {
                std::vector<MPS> copies;
                copies.reserve(states.size());
                for (const PyMPS *s : states) {
                    if (!s)
                        throw nb::type_error("mixture() needs MPS objects");
                    Reading<PyMPS> access(*s);
                    copies.push_back(s->value);
                }
                nb::gil_scoped_release unlocked;
                return PyMPO(MPO::mixture(probabilities, copies));
            },
            "probabilities"_a, "states"_a)
        .def_static(
            "product",
            [](const std::vector<const PyDensity *> &sites) {
                std::vector<Density> copies;
                copies.reserve(sites.size());
                for (const PyDensity *s : sites) {
                    if (!s)
                        throw nb::type_error("product() needs Density objects");
                    Reading<PyDensity> access(*s);
                    copies.push_back(s->value);
                }
                nb::gil_scoped_release unlocked;
                return PyMPO(MPO::product(copies));
            },
            "single_site"_a, "Product of one-qubit density matrices, site 0 first.")
        .def_static(
            "from_density",
            [](const PyDensity &rho, Truncation truncation) {
                return read(rho, [&](const Density &v) { return PyMPO(MPO::from_density(v, truncation)); });
            },
            "rho"_a, "truncation"_a = Truncation{0, 0})
        .def("qubits", [](const PyMPO &p) {
            Reading<PyMPO> access(p); // the site count is the size of the vector apply() replaces
            return p.value.qubits();
        })
        .def("tensors", [](const PyMPO &p) {
            Reading<PyMPO> access(p);
            return tensor_arrays(p.value.tensors());
        }, "NumPy copies of the site tensors.")
        .def(
            "reduced",
            [](const PyMPO &p, const std::vector<unsigned> &keep) {
                return read(p, [&](const MPO &v) { return PyDensity(v.reduced(keep)); });
            },
            "keep"_a, "Dense reduced density matrix of the listed sites.")
        .def("depolarize", [](PyMPO &p, unsigned site, double probability) {
            write(p, [&](MPO &v) { v.depolarize(site, probability); });
        }, "site"_a, "probability"_a)
        .def("dephase", [](PyMPO &p, unsigned site, double probability) {
            write(p, [&](MPO &v) { v.dephase(site, probability); });
        }, "site"_a, "probability"_a)
        .def("amplitude_damp", [](PyMPO &p, unsigned site, double probability) {
            write(p, [&](MPO &v) { v.amplitude_damp(site, probability); });
        }, "site"_a, "probability"_a)
        .def(
            "apply_kraus",
            [](PyMPO &p, unsigned site, const std::vector<MatrixIn> &operators) {
                auto ops = copy_operators(operators);
                write(p, [&](MPO &v) { v.apply_kraus(site, ops); });
            },
            "site"_a, "operators"_a)
        .def(
            "apply",
            [](PyMPO &p, const PyCircuit &circuit, Truncation truncation) {
                Reading<PyCircuit> reading(circuit);
                Writing<PyMPO> writing(p);
                nb::gil_scoped_release unlocked;
                return p.value.apply(circuit.value, truncation);
            },
            "circuit"_a, "truncation"_a = Truncation{0, 0})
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
            "sample_witness2",
            [](const PyMPO &p, std::size_t samples, std::uint64_t seed, unsigned prefix) {
                return read(p, [&](const MPO &v) { return v.sample_witness2(samples, seed, prefix); });
            },
            "samples"_a, "seed"_a, "prefix"_a = 0,
            "Sampled W2 of the chain or of its left block of `prefix` sites (0 = all).")
        .def(
            "prefix_charge_asymmetry",
            [](const PyMPO &p, unsigned count, std::size_t max_elements) {
                return read(p, [&](const MPO &v) { return v.prefix_charge_asymmetry(count, max_elements); });
            },
            "count"_a = 0, "max_elements"_a = replica_cap)
        .def("__repr__", [](const PyMPO &p) {
            Reading<PyMPO> access(p);
            return "<magicq.MPO qubits=" + std::to_string(p.value.qubits()) + ">";
        });
    auto copy_mpo = [](const PyMPO &p) { return read(p, [](const MPO &v) { return PyMPO(v); }); };
    mpo.def("copy", copy_mpo).def("__copy__", copy_mpo).def(
        "__deepcopy__", [copy_mpo](const PyMPO &p, nb::handle) { return copy_mpo(p); }, "memo"_a);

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
        .def_static("xxz", &OperatorMPO::xxz, "n"_a, "delta"_a = 1.0, "exchange"_a = 1.0)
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
        .def("qubits", &OperatorMPO::qubits)
        .def("tensors", [](const OperatorMPO &o) { return tensor_arrays(o.tensors()); })
        .def(
            "expectation",
            [](const OperatorMPO &o, const PyMPS &psi) {
                return read(psi, [&](const MPS &v) { return o.expectation(v); });
            },
            "state"_a);

    nb::class_<PyGroundState>(m, "GroundState")
        .def_ro("state", &PyGroundState::state, nb::rv_policy::reference_internal,
                "The ground-state MPS.")
        .def_ro("sweep_energies", &PyGroundState::sweep_energies)
        .def_ro("max_local_residual", &PyGroundState::max_local_residual)
        .def_ro("last_discarded_weight_sum", &PyGroundState::last_discarded_weight_sum)
        .def_ro("sweep_converged", &PyGroundState::sweep_converged);
    m.def(
        "dmrg",
        [](const OperatorMPO &hamiltonian, const PyMPS &initial, DmrgOptions options) {
            // `options` is a by-value snapshot taken while the GIL is held.
            GroundState g = read(initial, [&](const MPS &v) { return dmrg(hamiltonian, v, options); });
            return PyGroundState{PyMPS(std::move(g.state)), std::move(g.sweep_energies),
                                 g.max_local_residual, g.last_discarded_weight_sum,
                                 g.sweep_converged};
        },
        "hamiltonian"_a, "initial"_a, "options"_a = DmrgOptions{},
        "Two-site DMRG ground state of a Hermitian operator MPO.");
}
} // namespace magicq::python
