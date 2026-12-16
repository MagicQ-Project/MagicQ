// Two-site density-matrix renormalization group. White, doi:10.1103/PhysRevLett.69.2863;
// MPS sweep formulation, Schollwöck, doi:10.1016/j.aop.2010.09.012.
#include "local_solvers.hpp"
#include <Eigen/Eigenvalues>
#include <array>
#include <random>
namespace magicq {
using namespace detail;
using namespace detail::sweep;
namespace {
void put(SiteTensor &w, std::size_t l, std::size_t r, char name, double coeff) {
    std::array<Complex, 4> m{};
    switch (name) {
    case 'I':
        m = {1, 0, 0, 1};
        break;
    case 'X':
        m = {0, 1, 1, 0};
        break;
    case 'Y':
        m = {0, Complex(0, 1), Complex(0, -1), 0};
        break;
    case 'Z':
        m = {1, 0, 0, -1};
        break;
    default:
        throw std::invalid_argument("Pauli word expects I, X, Y or Z");
    }
    for (unsigned i = 0; i < 4; ++i)
        at(w, l, i, r) += coeff * m[i];
}
void optimize_pair(Chain &c, std::size_t i, const OperatorMPO &op, const Env &left, const Env &right,
                   bool forward, const DmrgOptions &opt, std::mt19937_64 &rng, double &residual,
                   double &discarded) {
    const auto l = c[i].left, r = c[i + 1].right;
    Effective h(left, right, op.tensors()[i], op.tensors()[i + 1]);
    auto solution = lowest(h, pair_vector(c, i), opt, rng);
    residual = std::max(residual, solution.residual);
    discarded += split_pair(c, i, pair_matrix(solution.vector, l, r), opt.truncation, forward, true);
}
} // namespace
OperatorMPO::OperatorMPO(Chain sites) : sites_(std::move(sites)) {
    validate_chain(sites_, 4);
}
OperatorMPO OperatorMPO::xxz(unsigned n, double delta, double exchange) {
    require(n > 0 && std::isfinite(delta) && std::isfinite(exchange), "invalid XXZ parameters");
    Chain out;
    for (unsigned q = 0; q < n; ++q) {
        auto w = site(q ? 5 : 1, 4, q + 1 == n ? 1 : 5);
        auto term = [&](unsigned a, unsigned b, char op, double weight) {
            if ((q == 0 && a != 0) || (q + 1 == n && b != 4))
                return;
            put(w, q ? a : 0, q + 1 == n ? 0 : b, op, weight);
        };
        term(0, 0, 'I', 1);
        term(4, 4, 'I', 1);
        for (unsigned k = 0; k < 3; ++k) {
            term(0, k + 1, "XYZ"[k], exchange * (k == 2 ? delta : 1) / 4);
            term(k + 1, 4, "XYZ"[k], 1);
        }
        out.push_back(std::move(w));
    }
    return OperatorMPO(std::move(out));
}
OperatorMPO OperatorMPO::ising(unsigned n, double field, double exchange, bool periodic) {
    return ising(n, field, exchange, periodic, 0.);
}
OperatorMPO OperatorMPO::ising(unsigned n, double field, double exchange, bool periodic,
                               double parity_bias) {
    require(n >= 2 && std::isfinite(field) && std::isfinite(exchange) && std::isfinite(parity_bias),
            "invalid Ising chain");
    // Paths from start (0) to end (2) generate -h Z and -J X X.
    // The fourth channel carries X on the first site through to X on the last.
    const unsigned parity_channel = periodic ? 4 : 3;
    const unsigned channels = parity_channel + (parity_bias != 0.);
    Chain chain;
    chain.reserve(n);
    for (unsigned q = 0; q < n; ++q) {
        const bool first = q == 0, last = q + 1 == n;
        auto w = site(first ? 1 : channels, 4, last ? 1 : channels);
        auto edge = [&](unsigned a, unsigned b, char op, double coefficient) {
            if ((!first || a == 0) && (!last || b == 2))
                put(w, first ? 0 : a, last ? 0 : b, op, coefficient);
        };
        edge(0, 0, 'I', 1);
        edge(2, 2, 'I', 1);
        edge(0, 2, 'Z', -field);
        edge(0, 1, 'X', -exchange);
        edge(1, 2, 'X', 1);
        if (periodic) {
            if (first)
                edge(0, 3, 'X', -exchange);
            else if (last)
                edge(3, 2, 'X', 1);
            else
                edge(3, 3, 'I', 1);
        }
        if (parity_bias != 0.) {
            if (first)
                edge(0, parity_channel, 'Z', -parity_bias);
            else if (last)
                edge(parity_channel, 2, 'Z', 1.);
            else
                edge(parity_channel, parity_channel, 'Z', 1.);
        }
        chain.push_back(std::move(w));
    }
    return OperatorMPO(std::move(chain));
}

OperatorMPO OperatorMPO::pauli_sum(const std::vector<PauliTerm> &terms) {
    require(!terms.empty() && !terms[0].word.empty(), "Hamiltonian needs nonempty Pauli words");
    const auto n = terms[0].word.size(), count = terms.size();
    for (const auto &t : terms)
        require(t.word.size() == n && std::isfinite(t.coefficient), "invalid Pauli term");
    Chain chain;
    for (std::size_t q = 0; q < n; ++q) {
        auto w = site(q ? count : 1, 4, q + 1 == n ? 1 : count);
        for (std::size_t k = 0; k < count; ++k)
            put(w, q ? k : 0, q + 1 == n ? 0 : k, terms[k].word[q], q == 0 ? terms[k].coefficient : 1.);
        chain.push_back(std::move(w));
    }
    return OperatorMPO(std::move(chain));
}
Complex OperatorMPO::expectation(const MPS &state) const {
    require(qubits() == state.qubits(), "Hamiltonian/state size mismatch");
    auto env = boundary();
    for (unsigned i = 0; i < qubits(); ++i)
        env = advance(env, state.tensors()[i], sites_[i], true);
    return env[0](0, 0);
}
GroundState dmrg(const OperatorMPO &op, const MPS &initial, DmrgOptions options) {
    const auto n = initial.qubits();
    require(op.qubits() == n && n >= 2, "two-site DMRG needs matching chains of at least two sites");
    require(options.sweeps > 0 && options.krylov_dimension >= 2 && std::isfinite(options.tolerance) &&
                options.tolerance > 0,
            "invalid DMRG solver options");
    auto c = initial.tensors();
    right_canonical(c);
    std::vector<Env> left(n + 1), right(n + 1);
    left[0] = boundary();
    right[n] = boundary();
    for (unsigned i = n; i > 0; --i)
        right[i - 1] = advance(right[i], c[i - 1], op.tensors()[i - 1], false);
    std::vector<double> history;
    double residual = 0, discarded = 0;
    require(options.local_restarts > 0 && std::isfinite(options.initial_jitter) &&
                options.initial_jitter >= 0,
            "invalid local DMRG restart or jitter setting");
    bool converged = false;
    std::mt19937_64 rng(options.seed);
    for (unsigned sweep = 0; sweep < options.sweeps; ++sweep) {
        residual = 0;
        discarded = 0;
        for (unsigned i = 0; i + 1 < n; ++i) {
            optimize_pair(c, i, op, left[i], right[i + 2], true, options, rng, residual, discarded);
            left[i + 1] = advance(left[i], c[i], op.tensors()[i], true);
        }
        for (unsigned j = n - 1; j > 0; --j) {
            optimize_pair(c, j - 1, op, left[j - 1], right[j + 1], false, options, rng, residual,
                          discarded);
            right[j] = advance(right[j + 1], c[j], op.tensors()[j], false);
        }
        auto energy = advance(right[1], c[0], op.tensors()[0], false).front()(0, 0);
        require(std::isfinite(energy.real()) &&
                    std::abs(energy.imag()) <= 1e-8 * (1 + std::abs(energy.real())),
                "non-real DMRG energy");
        history.push_back(energy.real());
        if (history.size() > 1 &&
            std::abs(history.back() - history[history.size() - 2]) <=
                options.tolerance * (1 + std::abs(energy.real())) &&
            residual <= options.tolerance * (1 + std::abs(energy.real()))) {
            converged = true;
            break;
        }
    }
    return {MPS(std::move(c)), std::move(history), residual, discarded, converged};
}
} // namespace magicq
