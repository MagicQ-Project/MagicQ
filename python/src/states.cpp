// Gates, circuits and dense states.
#include "common.hpp"
#include <nanobind/stl/complex.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

namespace magicq::python {
using namespace nb::literals;

namespace {
template <class S> std::string describe(const S &, unsigned qubits) {
    return "<magicq." + std::string(S::name) + " qubits=" + std::to_string(qubits) + ">";
}
nb::ndarray<nb::numpy, std::uint64_t> draws_array(const std::vector<std::size_t> &draws) {
    std::vector<std::uint64_t> values(draws.begin(), draws.end());
    const std::vector<std::size_t> shape{values.size()};
    return numpy_array(std::move(values), shape);
}
// Apply a circuit to a guarded target: the circuit is read, the target written.
template <class S> void apply_circuit(const PyCircuit &circuit, S &target) {
    Reading<PyCircuit> reading(circuit);
    Writing<S> writing(target);
    nb::gil_scoped_release unlocked;
    circuit.value.apply(target.value);
}
// copy(), __copy__ and __deepcopy__ for a guarded class.
template <class S> void add_copies(nb::class_<S> &cls) {
    auto copy = [](const S &s) { return read(s, [](const auto &v) { return S(v); }); };
    cls.def("copy", copy, "An independent copy.")
        .def("__copy__", copy)
        .def("__deepcopy__", [copy](const S &s, nb::handle) { return copy(s); }, "memo"_a);
}
using CircuitMethod = Circuit &(Circuit::*)(unsigned);
using RotationMethod = Circuit &(Circuit::*)(unsigned, double);
using PairMethod = Circuit &(Circuit::*)(unsigned, unsigned);
} // namespace

void bind_states(nb::module_ &m) {
    nb::class_<Gate>(m, "Gate", "An immutable gate: sites and a row-major unitary, site 0 first.")
        .def(
            "__init__",
            [](Gate *g, std::vector<unsigned> sites, const MatrixIn &matrix) {
                new (g) Gate(std::move(sites), copy_square(matrix, "gate matrix"));
            },
            "sites"_a, "matrix"_a)
        .def("sites", &Gate::sites, "Return the ordered target qubits.")
        .def(
            "matrix",
            [](const Gate &g) { return matrix_array(g.matrix(), std::size_t{1} << g.sites().size()); },
            "Return the gate matrix in the basis defined by the ordered sites.");

    // ---- Circuit ------------------------------------------------------------------------------
    nb::class_<PyCircuit> circuit(m, "Circuit",
                                  "A gate list on a fixed register. Builder methods change the "
                                  "circuit and return it, so calls chain: "
                                  "Circuit(1).h(0).t(0).apply(psi).");
    circuit
        .def(
            "__init__", [](PyCircuit *c, unsigned qubits) { new (c) PyCircuit(Circuit(qubits)); },
            "qubits"_a)
        .def(
            "qubits", [](const PyCircuit &c) { return c.value.qubits(); },
            "Return the number of qubits.")
        .def(
            "gates",
            [](const PyCircuit &c) {
                Reading<PyCircuit> access(c);
                return c.value.gates();
            },
            "Return the ordered sequence of gates.")
        .def(
            "__len__",
            [](const PyCircuit &c) {
                Reading<PyCircuit> access(c);
                return c.value.gates().size();
            },
            "Number of gates currently in the circuit.")
        .def("__repr__",
             [](const PyCircuit &c) {
                 Reading<PyCircuit> access(c);
                 return "<magicq.Circuit qubits=" + std::to_string(c.value.qubits()) +
                        " gates=" + std::to_string(c.value.gates().size()) + ">";
             })
        .def(
            "add",
            [](PyCircuit &c, const Gate &gate) -> PyCircuit & {
                Writing<PyCircuit> access(c);
                c.value.add(gate);
                return c;
            },
            "gate"_a, nb::rv_policy::reference, "Append a gate and return this circuit for chaining.")
        .def(
            "adjoint",
            [](const PyCircuit &c) {
                return read(c, [](const Circuit &v) { return PyCircuit(v.adjoint()); });
            },
            "The inverse circuit.")
        .def(
            "apply", [](const PyCircuit &c, PyState &s) { apply_circuit(c, s); }, "state"_a,
            "Apply every gate in order, in place.")
        .def(
            "apply", [](const PyCircuit &c, PyDensity &s) { apply_circuit(c, s); }, "state"_a)
        .def("apply", [](const PyCircuit &c, PyPauliDensity &s) { apply_circuit(c, s); }, "state"_a);
    add_copies(circuit);
    const std::pair<const char *, CircuitMethod> single[] = {{"h", &Circuit::h}, {"x", &Circuit::x},
                                                             {"y", &Circuit::y}, {"z", &Circuit::z},
                                                             {"s", &Circuit::s}, {"t", &Circuit::t}};
    for (const auto &[name, method] : single)
        circuit.def(
            name,
            [method = method](PyCircuit &c, unsigned q) -> PyCircuit & {
                Writing<PyCircuit> access(c);
                (c.value.*method)(q);
                return c;
            },
            "qubit"_a, nb::rv_policy::reference,
            "Append this single-qubit gate and return the circuit.");
    const std::pair<const char *, RotationMethod> rotations[] = {
        {"rx", &Circuit::rx}, {"ry", &Circuit::ry}, {"rz", &Circuit::rz}};
    for (const auto &[name, method] : rotations)
        circuit.def(
            name,
            [method = method](PyCircuit &c, unsigned q, double angle) -> PyCircuit & {
                Writing<PyCircuit> access(c);
                (c.value.*method)(q, angle);
                return c;
            },
            "qubit"_a, "angle"_a, nb::rv_policy::reference,
            "Append a rotation in radians about the indicated axis and return the circuit.");
    const std::pair<const char *, PairMethod> pairs[] = {
        {"cnot", &Circuit::cnot}, {"cz", &Circuit::cz}, {"swap", &Circuit::swap}};
    for (const auto &[name, method] : pairs)
        circuit.def(
            name,
            [method = method](PyCircuit &c, unsigned a, unsigned b) -> PyCircuit & {
                Writing<PyCircuit> access(c);
                (c.value.*method)(a, b);
                return c;
            },
            "a"_a, "b"_a, nb::rv_policy::reference,
            "Append this two-qubit gate in site order and return the circuit.");
    m.def(
        "xxz_step",
        [](unsigned sites, double dt, double delta, double exchange) {
            return PyCircuit(xxz_step(sites, dt, delta, exchange));
        },
        "sites"_a, "dt"_a, "delta"_a = 1.0, "exchange"_a = 1.0,
        "One second-order Trotter step of the open XXZ chain.");

    // ---- State --------------------------------------------------------------------------------
    nb::class_<PyState> state(m, "State",
                              "A normalized pure state of n qubits. Qubit 0 is the least "
                              "significant bit of the basis index. MagicQ owns a copy of the "
                              "amplitudes; use magicq.moments(array) to read a NumPy array in "
                              "place instead.");
    state
        .def(
            "__init__",
            [](PyState *s, const VectorIn &amplitudes) {
                auto values = copy_vector(amplitudes);
                new (s) PyState(without_gil([&] { return State(std::move(values)); }));
            },
            "amplitudes"_a, "Copy normalized amplitudes (length 2^n) into a new state.")
        .def(
            "__init__",
            [](PyState *s, std::vector<Complex> amplitudes) {
                new (s) PyState(without_gil([&] { return State(std::move(amplitudes)); }));
            },
            "amplitudes"_a)
        .def_static(
            "zero", [](unsigned n) { return PyState(without_gil([&] { return State::zero(n); })); },
            "n"_a, "Construct the computational all-zero state.")
        .def_static(
            "basis",
            [](unsigned n, std::size_t index) {
                return PyState(without_gil([&] { return State::basis(n, index); }));
            },
            "n"_a, "index"_a, "Construct a computational basis vector at the given index.")
        .def_static(
            "plus", [](unsigned n) { return PyState(without_gil([&] { return State::plus(n); })); },
            "n"_a, "Prepare all qubits in the positive X eigenstate.")
        .def(
            "qubits", [](const PyState &s) { return s.value.qubits(); }, "Return the number of qubits.")
        .def(
            "amplitudes",
            [](const PyState &s) {
                return vector_array(read(s, [](const State &v) { return v.amplitudes(); }));
            },
            "A NumPy copy of the amplitudes.")
        .def(
            "probability",
            [](const PyState &s, std::size_t index) {
                Reading<PyState> access(s);
                return s.value.probability(index);
            },
            "index"_a, "Probability of the specified computational basis index.")
        .def(
            "sample_basis",
            [](const PyState &s, std::size_t shots, std::uint64_t seed) {
                return draws_array(
                    read(s, [&](const State &v) { return v.sample_basis(shots, seed); }));
            },
            "shots"_a, "seed"_a, "Draw computational basis indices without collapsing the state.")
        .def(
            "apply", [](PyState &s, const Gate &g) { write(s, [&](State &v) { v.apply(g); }); },
            "gate"_a, "Apply the supplied gate in place.")
        .def("__repr__", [](const PyState &s) { return describe(s, s.value.qubits()); });
    add_copies(state);

    m.def(
        "evolve_exact",
        [](const PyState &psi, const MatrixIn &hamiltonian, double time) {
            auto h = copy_square(hamiltonian, "Hamiltonian");
            return read(psi, [&](const State &v) { return PyState(evolve_exact(v, h, time)); });
        },
        "psi"_a, "hamiltonian"_a, "time"_a, "exp(-i H t)|psi> for a Hermitian H, hbar = 1.");
    m.def(
        "xxz_hamiltonian",
        [](unsigned n, double delta, double exchange) {
            auto h = [&] {
                nb::gil_scoped_release unlocked;
                return xxz_hamiltonian(n, delta, exchange);
            }();
            return matrix_array(std::move(h), std::size_t{1} << n);
        },
        "n"_a, "delta"_a = 1.0, "exchange"_a = 1.0, "Dense open XXZ Hamiltonian.");

    // ---- Density ------------------------------------------------------------------------------
    nb::class_<PyDensity> density(m, "Density",
                                  "A dense density matrix of n qubits, row-major, owned by "
                                  "MagicQ.");
    density
        .def_static(
            "from_matrix",
            [](const MatrixIn &matrix) {
                auto values = copy_square(matrix, "density matrix");
                const unsigned n = qubits_of(matrix.shape(0));
                nb::gil_scoped_release unlocked;
                return PyDensity(Density::from_matrix(n, std::move(values)));
            },
            "matrix"_a, "Copy a Hermitian, positive, unit-trace 2^n x 2^n matrix into a new density.")
        .def_static(
            "pure",
            [](const PyState &psi) {
                return read(psi, [](const State &v) { return PyDensity(Density::pure(v)); });
            },
            "psi"_a, "Form the rank-one projector of a pure state.")
        .def_static(
            "maximally_mixed",
            [](unsigned n) {
                nb::gil_scoped_release unlocked;
                return PyDensity(Density::maximally_mixed(n));
            },
            "n"_a, "Construct the normalized identity on the register.")
        .def_static(
            "mixture",
            [](const std::vector<double> &probabilities, nb::typed<nb::sequence, PyState> states) {
                auto copies = copy_values<PyState>(states, "mixture() needs State objects");
                nb::gil_scoped_release unlocked;
                return PyDensity(Density::mixture(probabilities, copies));
            },
            "probabilities"_a, "states"_a, "Construct a statistical mixture with the supplied weights.")
        .def(
            "qubits", [](const PyDensity &r) { return r.value.qubits(); },
            "Return the number of qubits.")
        .def(
            "dimension", [](const PyDensity &r) { return r.value.dimension(); },
            "Dimension of the Hilbert space.")
        .def(
            "elements",
            [](const PyDensity &r) {
                return matrix_array(read(r, [](const Density &v) { return v.elements(); }),
                                    r.value.dimension());
            },
            "A NumPy copy of the matrix.")
        .def(
            "probability",
            [](const PyDensity &r, std::size_t index) {
                Reading<PyDensity> access(r);
                return r.value.probability(index);
            },
            "index"_a, "Probability of the specified computational basis index.")
        .def(
            "sample_basis",
            [](const PyDensity &r, std::size_t shots, std::uint64_t seed) {
                return draws_array(
                    read(r, [&](const Density &v) { return v.sample_basis(shots, seed); }));
            },
            "shots"_a, "seed"_a, "Draw computational basis indices without collapsing the state.")
        .def(
            "purity",
            [](const PyDensity &r) { return read(r, [](const Density &v) { return v.purity(); }); },
            "Trace of the squared density operator.")
        .def(
            "von_neumann_entropy",
            [](const PyDensity &r) {
                return read(r, [](const Density &v) { return v.von_neumann_entropy(); });
            },
            "Entropy in bits.")
        .def(
            "reduced",
            [](const PyDensity &r, const std::vector<unsigned> &keep) {
                return read(r, [&](const Density &v) { return PyDensity(v.reduced(keep)); });
            },
            "keep"_a, "Partial trace onto the listed qubits.")
        .def(
            "apply", [](PyDensity &r, const Gate &g) { write(r, [&](Density &v) { v.apply(g); }); },
            "gate"_a, "Apply the supplied gate in place.")
        .def(
            "depolarize",
            [](PyDensity &r, unsigned q, double p) {
                write(r, [&](Density &v) { v.depolarize(q, p); });
            },
            "qubit"_a, "probability"_a, "rho -> (1-p) rho + p tr_q(rho) (x) I/2 on qubit q.")
        .def(
            "dephase",
            [](PyDensity &r, unsigned q, double p) { write(r, [&](Density &v) { v.dephase(q, p); }); },
            "qubit"_a, "probability"_a, "Apply local dephasing in the computational basis in place.")
        .def(
            "amplitude_damp",
            [](PyDensity &r, unsigned q, double p) {
                write(r, [&](Density &v) { v.amplitude_damp(q, p); });
            },
            "qubit"_a, "probability"_a, "Apply the amplitude damping channel to one site in place.")
        .def(
            "apply_kraus",
            [](PyDensity &r, const std::vector<unsigned> &sites,
               const std::vector<MatrixIn> &operators) {
                auto ops = copy_operators(operators);
                write(r, [&](Density &v) { v.apply_kraus(sites, ops); });
            },
            "sites"_a, "operators"_a, "A trace-preserving channel on one or two sites.")
        .def("__repr__", [](const PyDensity &r) { return describe(r, r.value.qubits()); });
    add_copies(density);

    m.def(
        "gibbs",
        [](const MatrixIn &hamiltonian, double beta) {
            auto h = copy_square(hamiltonian, "Hamiltonian");
            const unsigned n = qubits_of(hamiltonian.shape(0));
            nb::gil_scoped_release unlocked;
            return PyDensity(gibbs(n, h, beta));
        },
        "hamiltonian"_a, "beta"_a, "exp(-beta H) / Z for a Hermitian 2^n x 2^n H.");

    // ---- PauliDensity -------------------------------------------------------------------------
    nb::class_<PyPauliDensity> pauli(m, "PauliDensity",
                                     "A mixed state stored as its 4^n real Pauli coefficients "
                                     "tr(rho P). Site 0 is the least significant base-four digit "
                                     "in the order I, X, Y, Z.");
    pauli
        .def_static(
            "zero",
            [](unsigned n) {
                nb::gil_scoped_release unlocked;
                return PyPauliDensity(PauliDensity::zero(n));
            },
            "qubits"_a, "Construct the computational all-zero state.")
        .def_static(
            "from_density",
            [](const PyDensity &rho) {
                return read(rho, [](const Density &v) {
                    return PyPauliDensity(PauliDensity::from_density(v));
                });
            },
            "rho"_a, "Transform a dense state to real Pauli coefficients.")
        .def(
            "qubits", [](const PyPauliDensity &p) { return p.value.qubits(); },
            "Return the number of qubits.")
        .def(
            "coefficients",
            [](const PyPauliDensity &p) {
                auto values = read(p, [](const PauliDensity &v) { return v.coefficients(); });
                const std::vector<std::size_t> shape{values.size()};
                return numpy_array(std::move(values), shape);
            },
            "A NumPy copy of the 4^n coefficients.")
        .def(
            "coefficient",
            [](const PyPauliDensity &p, std::size_t x, std::size_t z) {
                Reading<PyPauliDensity> access(p);
                return p.value.coefficient(x, z);
            },
            "x"_a, "z"_a, "Return the expectation for the requested Pauli operator.")
        .def(
            "depolarize",
            [](PyPauliDensity &p, unsigned site, double probability) {
                write(p, [&](PauliDensity &v) { v.depolarize(site, probability); });
            },
            "site"_a, "probability"_a, "Apply a local depolarizing channel in place.")
        .def(
            "apply",
            [](PyPauliDensity &p, const Gate &g, double local) {
                write(p, [&](PauliDensity &v) { v.apply(g, local); });
            },
            "gate"_a, "local_depolarization"_a = 0.0,
            "Conjugate by the gate, then depolarize each of its sites independently.")
        .def("__repr__", [](const PyPauliDensity &p) { return describe(p, p.value.qubits()); });
    add_copies(pauli);
}
} // namespace magicq::python
