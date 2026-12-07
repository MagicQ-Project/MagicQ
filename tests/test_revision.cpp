#include "../applications/charge_input.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <magicq/models.hpp>
#include <magicq/tensor_networks.hpp>
#include <random>
#include <stdexcept>
#include <string>

using namespace magicq;

namespace {
void require_close(Complex actual, Complex reference, double tol, const char *name) {
    if (!(std::abs(actual - reference) <= tol))
        throw std::runtime_error(name);
}

State random_state(unsigned n, std::mt19937_64 &rng) {
    std::normal_distribution<double> normal;
    Amplitudes a(std::size_t(1) << n);
    double norm = 0;
    for (auto &v : a) {
        v = {normal(rng), normal(rng)};
        norm += std::norm(v);
    }
    for (auto &v : a)
        v /= std::sqrt(norm);
    return State(std::move(a));
}

// Embed the full 4x4 matrix by comparing bra and ket bit strings independently.
State embed(const Gate &gate, const State &psi) {
    auto first = gate.sites()[0], second = gate.sites()[1];
    auto local = [&](std::size_t bits) { return ((bits >> first) & 1) + 2 * ((bits >> second) & 1); };
    auto mask = (std::size_t(1) << first) | (std::size_t(1) << second);
    const auto &v = psi.amplitudes();
    Amplitudes out(v.size());
    for (std::size_t i = 0; i < v.size(); ++i)
        for (std::size_t j = 0; j < v.size(); ++j)
            if (((i ^ j) & ~mask) == 0)
                out[i] += gate.matrix()[4 * local(i) + local(j)] * v[j];
    return State(std::move(out));
}
void gate_test() {
    std::mt19937_64 rng(3205);
    auto a = random_state(4, rng), b = random_state(4, rng);
    for (unsigned i = 0; i < 4; ++i)
        for (unsigned j = 0; j < 4; ++j) {
            if (i == j)
                continue;
            const auto g = haar_charge_gate(i, j, rng);
            auto expected_a = embed(g, a), expected_b = embed(g, b);
            auto result = a;
            result.apply(g);
            for (std::size_t k = 0; k < 16; ++k)
                require_close(result.amplitudes()[k], expected_a.amplitudes()[k], 8e-15, "charge gate");
            auto rho = Density::mixture({.25, .75}, {a, b});
            rho.apply(g);
            auto reference = Density::mixture({.25, .75}, {expected_a, expected_b});
            for (std::size_t k = 0; k < 256; ++k)
                require_close(rho.elements()[k], reference.elements()[k], 8e-15, "strided charge gate");
        }
}
void covariance_test() {
    for (unsigned n : {4u, 16u, 24u, 64u, 128u}) {
        const auto l = study::charge_factor(n);
        for (unsigned i = 0; i < n; ++i)
            for (unsigned j = 0; j <= i; ++j) {
                double v = 0, r = double(i) - double(j);
                for (unsigned k = 0; k <= j; ++k)
                    v += l[i * n + k] * l[j * n + k];
                require_close(v, .04 * std::exp(-r * r / 32), 4e-15, "Gaussian charge covariance");
            }
        std::mt19937_64 rng(921);
        for (double z : study::initial_charge_field(n, rng))
            if (!std::isfinite(z))
                throw std::runtime_error("non-finite initial charge");
    }
}
void ising_test() {
    std::mt19937_64 rng(711);
    for (unsigned n : {2u, 4u, 6u}) {
        auto state = MPS::from_state(random_state(n, rng));
        for (bool periodic : {false, true}) {
            std::vector<PauliTerm> terms;
            for (unsigned j = 0; j < n; ++j) {
                std::string z(n, 'I');
                z[j] = 'Z';
                terms.push_back({-.71, z});
                if (periodic || j + 1 < n) {
                    std::string xx(n, 'I');
                    xx[j] = xx[(j + 1) % n] = 'X';
                    terms.push_back({1.23, xx});
                }
            }
            auto H = OperatorMPO::ising(n, .71, -1.23, periodic);
            require_close(H.expectation(state), OperatorMPO::pauli_sum(terms).expectation(state), 8e-13,
                          "finite-state Ising MPO");
            terms.push_back({-.5, std::string(n, 'Z')});
            require_close(OperatorMPO::ising(n, .71, -1.23, periodic, .5).expectation(state),
                          OperatorMPO::pauli_sum(terms).expectation(state), 8e-13,
                          "parity-biased Ising MPO");
        }
    }
    constexpr unsigned n = 6;
    auto H = OperatorMPO::ising(n, 1., 1., true);
    DmrgOptions opts;
    opts.initial_jitter = 0;
    opts.truncation = {8, 1e-14};
    auto gs = dmrg(H, MPS::product("000000"), opts);
    double energy = 0;
    for (unsigned j = 0; j < n; ++j) {
        double k = (2 * j + 1) * std::acos(-1.) / n;
        energy -= std::hypot(1. - std::cos(k), std::sin(k));
    }
    require_close(gs.sweep_energies.back(), energy, 2e-9, "even-sector ring energy");
    require_close(OperatorMPO::pauli_sum({{1., "ZZZZZZ"}}).expectation(gs.state), 1., 2e-10,
                  "even-sector ring parity");
}
void cutoff_test() {
    for (double f : {-1., 1., std::numeric_limits<double>::quiet_NaN()}) {
        try {
            EdgeReplica invalid(4, 12, f);
        } catch (const std::invalid_argument &) {
            continue;
        }
        throw std::runtime_error("invalid replica cutoff accepted");
    }
    EdgeReplica old(6, 24), specified(6, 24, 1e-13);
    for (auto [i, j] : {std::pair<unsigned, unsigned>{0, 3}, {1, 4}, {2, 5}, {3, 4}}) {
        old.twirl(i, j);
        specified.twirl(i, j);
    }
    const auto a = old.purities("010101", .73), b = specified.purities("010101", .73);
    require_close(a.first, b.first, 1e-13, "legacy edge purity");
    require_close(a.second, b.second, 1e-13, "legacy edge coherence");
    if (specified.largest_bond() < 6 || specified.largest_bond() > 24 ||
        !(specified.largest_discarded_fraction() >= 0))
        throw std::runtime_error("edge diagnostics");
}
void prefix_test() {
    std::mt19937_64 rng(6502);
    auto state = random_state(5, rng);
    auto psi = MPS::from_state(state);
    auto mpo = MPO::pure(psi);
    auto rho = Density::pure(state);
    // Include genuinely mixed tensors with imaginary coherences and varying bonds.
    mpo.amplitude_damp(2, .31);
    rho.amplitude_damp(2, .31);
    auto path = mpo.prefix_moments();
    auto asymmetry = mpo.prefix_charge_asymmetry();
    auto pure_reference = Density::pure(state);
    for (unsigned j = 1; j <= 5; ++j) {
        std::vector<unsigned> keep;
        for (unsigned k = 0; k < j; ++k)
            keep.push_back(k);
        auto direct = pure_reference.reduced(keep), block = psi.reduced(keep);
        for (std::size_t k = 0; k < direct.elements().size(); ++k)
            require_close(block.elements()[k], direct.elements()[k], 2e-13, "prefix Gram density");
        auto exact = moments(rho.reduced(keep));
        const auto dephased = charge_asymmetry(rho.reduced(keep));
        require_close(asymmetry[j - 1].log_purity, std::log(exact.purity), 2e-12, "MPO block purity");
        require_close(asymmetry[j - 1].log_dephased_purity, dephased.log_dephased_purity, 2e-12,
                      "MPO block charge dephasing");
        require_close(asymmetry[j - 1].asymmetry_nats, dephased.asymmetry_nats, 2e-12,
                      "MPO block asymmetry");
        require_close(path[j - 1].purity, exact.purity, 2e-12, "MPO prefix purity");
        require_close(path[j - 1].fourth_moment, exact.fourth_moment, 2e-12,
                      "MPO prefix fourth moment");
        require_close(path[j - 1].witness2, exact.witness2, 2e-11, "MPO prefix witness");
    }
    // Prefixes of arbitrary verified MPOs need the true traced suffix, including complex gauge.
    auto t = mpo.tensors();
    for (auto &v : t[1].data)
        v *= Complex(0., 2.);
    for (auto &v : t[2].data)
        v /= Complex(0., 2.);
    auto transformed = MPO::from_verified_tensors(std::move(t));
    auto gauged = transformed.prefix_moments(3);
    auto gauged_charge = transformed.prefix_charge_asymmetry(3);
    for (unsigned i = 0; i < 3; ++i)
        require_close(gauged[i].witness2, path[i].witness2, 1e-11, "prefix gauge invariance");
    for (unsigned i = 0; i < 3; ++i)
        require_close(gauged_charge[i].asymmetry_nats, asymmetry[i].asymmetry_nats, 1e-11,
                      "charge prefix gauge invariance");
    bool limited = false;
    try {
        (void)mpo.prefix_charge_asymmetry(5, 2);
    } catch (const std::length_error &) {
        limited = true;
    }
    if (!limited)
        throw std::runtime_error("charge-table budget ignored");
    // Move the orthogonality center across different cuts in sequential calls.
    // Compare the entire complex density of every prefix after each move.
    for (auto pair : {std::pair<unsigned, unsigned>{0, 4}, {3, 1}, {0, 1}, {2, 4}}) {
        Circuit next(5);
        next.add(haar_charge_gate(pair.first, pair.second, rng)).rx(0, .18).rz(3, -.71);
        psi.apply(next, {0, 0});
        next.apply(state);
        std::vector<unsigned> keep;
        auto full = Density::pure(state);
        require_close(psi.reduced(keep).elements().front(), 1., 1e-13, "empty block");
        for (unsigned q = 0; q < 5; ++q) {
            keep.push_back(q);
            const auto ref = full.reduced(keep), got = psi.reduced(keep);
            for (std::size_t i = 0; i < ref.elements().size(); ++i)
                require_close(ref.elements()[i], got.elements()[i], 3e-12, "moving center prefix");
        }
    }
}
void schmidt_test() {
    // A known rank-16 Schmidt spectrum across the central bond; all other
    // cuts have rank at most eight. Nonzero complex phases test the adjoints.
    Amplitudes v(256);
    double retained = 0.;
    for (unsigned j = 0; j < 16; ++j) {
        const double p = (16. - j) / 136.;
        v[17 * j] = std::polar(std::sqrt(p), .37 * j);
        if (j < 8)
            retained += p;
    }
    State state(v);
    auto chain = MPS::from_state(state, {0, 0});
    auto probabilities = chain.schmidt_probabilities(4);
    if (probabilities.size() != 16)
        throw std::runtime_error("incorrect central Schmidt rank");
    for (unsigned j = 0; j < 16; ++j)
        require_close(probabilities[j], (16. - j) / 136., 4e-14, "Schmidt weights");
    Circuit move(8);
    move.ry(6, .28).cz(7, 4).swap(1, 5).y(2).z(3).s(0);
    auto moved = state;
    move.apply(moved);
    chain.apply(move, {0, 0});
    std::vector<unsigned> keep;
    for (unsigned cut = 0; cut <= 8; ++cut) {
        const auto rho = Density::pure(moved).reduced(keep);
        require_close(chain.entanglement_entropy(cut), rho.von_neumann_entropy(),
                      3e-12, "moving center entropy on every cut");
        if (cut < 8)
            keep.push_back(cut);
    }
    move.adjoint().apply(moved);
    for (unsigned j = 0; j < 256; ++j)
        require_close(moved.amplitudes()[j], v[j], 1e-13, "circuit adjoint");
    auto gate = State::zero(2);
    Circuit(2).ry(0, std::acos(-1.) / 2).s(0).y(0).z(0).swap(0, 1).x(0).cz(0, 1).apply(gate);
    const double f = std::sqrt(.5);
    require_close(gate.amplitudes()[1], f, 2e-14, "elementary gate orientation");
    require_close(gate.amplitudes()[3], Complex(0, f), 2e-14, "elementary gate phase");
    require_close(Density::maximally_mixed(3).von_neumann_entropy(), 3., 1e-13, "mixed entropy");
    require_close(MPS::product(std::string(180, '1')).entanglement_entropy(90), 0., 1e-15,
                  "wide product-state entropy");
    bool rejected = false;
    try {
        (void)chain.schmidt_probabilities(9);
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    if (!rejected)
        throw std::runtime_error("out-of-range Schmidt cut accepted");
    auto exact = MPS::from_state(state, {0, 0}).state();
    auto bounded = MPS::from_state(state, {8, 0}).state();
    for (unsigned i = 0; i < 256; ++i) {
        require_close(exact.amplitudes()[i], v[i], 3e-13, "complex rank-16 reconstruction");
        const auto expected = (i % 17 == 0 && i / 17 < 8) ? v[i] / std::sqrt(retained) : Complex{};
        require_close(bounded.amplitudes()[i], expected, 3e-13, "known truncated Schmidt state");
    }
}
} // namespace

int main(int argc, char **argv) try {
    const std::string suite = argc == 2 ? argv[1] : "";
    if (suite == "gate")
        gate_test();
    else if (suite == "covariance")
        covariance_test();
    else if (suite == "ising")
        ising_test();
    else if (suite == "cutoff")
        cutoff_test();
    else if (suite == "schmidt")
        schmidt_test();
    else if (suite == "prefix")
        prefix_test();
    else
        throw std::invalid_argument("unknown revision test");
    std::cout << "passed " << suite << '\n';
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
