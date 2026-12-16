#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <magicq/magicq.hpp>
#include <map>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
namespace {
using namespace magicq;
const double pi = std::acos(-1.0);
void check(bool ok, const std::string &msg) {
    if (!ok)
        throw std::runtime_error(msg);
}
void near(Complex a, Complex b, double eps = 2e-10) {
    if (!(std::abs(a - b) <= eps)) {
        std::cerr << "observed " << a << ", expected " << b << ", tolerance " << eps << '\n';
        throw std::runtime_error("numerical mismatch");
    }
}
void same(const Amplitudes &a, const Amplitudes &b, double eps = 2e-10) {
    check(a.size() == b.size(), "dimension mismatch");
    for (std::size_t i = 0; i < a.size(); ++i)
        near(a[i], b[i], eps);
}
void same(const Moments &a, const Moments &b) {
    near(a.purity, b.purity);
    near(a.fourth_moment, b.fourth_moment);
    near(a.sre2, b.sre2);
    near(a.witness2, b.witness2);
    if (!a.weight_fourth.empty() && !b.weight_fourth.empty()) {
        check(a.weight_fourth.size() == b.weight_fourth.size(), "weight dimensions");
        check(a.weight_second.size() == a.weight_fourth.size() &&
                  b.weight_second.size() == b.weight_fourth.size(),
              "purity weight dimensions");
        for (std::size_t k = 0; k < a.weight_fourth.size(); ++k) {
            near(a.weight_fourth[k], b.weight_fourth[k]);
            near(a.weight_second[k], b.weight_second[k]);
        }
    }
}
template <class F> void rejects(F &&f) {
    try {
        f();
    } catch (const std::exception &) {
        return;
    }
    throw std::runtime_error("missing validation");
}
State t_state() {
    auto s = State::plus(1);
    Circuit(1).t(0).apply(s);
    return s;
}
State fixture(unsigned n, unsigned seed) {
    std::mt19937_64 rng(seed);
    auto draw = [&]() { return double(rng() >> 11) * 0x1.0p-52 - 1; };
    Amplitudes a(std::size_t{1} << n);
    double norm = 0;
    for (auto &v : a) {
        v = {draw(), draw()};
        norm += std::norm(v);
    }
    for (auto &v : a)
        v /= std::sqrt(norm);
    return State(std::move(a));
}
double independent_pauli(const Density &rho, std::size_t x, std::size_t z) {
    const std::array<Amplitudes, 4> local = {
        Amplitudes{1, 0, 0, 1}, {0, 1, 1, 0}, {1, 0, 0, -1}, {0, Complex(0, -1), Complex(0, 1), 0}};
    Complex sum = 0;
    auto d = rho.dimension();
    for (std::size_t i = 0; i < d; ++i)
        for (std::size_t j = 0; j < d; ++j) {
            Complex value = 1;
            for (unsigned q = 0; q < rho.qubits(); ++q)
                value *=
                    local[((x >> q) & 1) + 2 * ((z >> q) & 1)][2 * ((j >> q) & 1) + ((i >> q) & 1)];
            sum += rho.elements()[i * d + j] * value;
        }
    near(sum.imag(), 0);
    return sum.real();
}
void states() {
    auto a = State::basis(3, 4);
    Circuit(3).x(0).apply(a);
    near(a.probability(5), 1);
    auto s = State::zero(2);
    Circuit(2).h(1).cnot(1, 0).apply(s);
    near(s.probability(0), .5);
    near(s.probability(3), .5);
    auto rho = Density::pure(s);
    same(rho.reduced({0}).elements(), Density::maximally_mixed(1).elements());
    near(rho.reduced({}).probability(0), 1);
    for (const auto &shots : {s.sample_basis(600, 41), rho.sample_basis(600, 41)}) {
        unsigned zero = 0;
        for (auto x : shots) {
            check(x == 0 || x == 3, "Bell correlation");
            zero += x == 0;
        }
        check(zero > 245 && zero < 355, "Bell frequency");
    }
    near(pauli_expectation(s, 3, 3), -1);
    near(pauli_expectation(s, 3, 0), 1);
    auto y = State({std::sqrt(.5), Complex(0, std::sqrt(.5))});
    near(pauli_expectation(y, 1, 1), 1);
    auto mixed = Density::mixture({.5, .5}, {State::zero(1), State::basis(1, 1)});
    near(mixed.purity(), .5);
    auto ordered = Density::pure(State::basis(3, 4));
    near(ordered.reduced({2, 0}).probability(1), 1);
    near(ordered.reduced({0, 2}).probability(2), 1);
}
void pure() {
    const auto t = t_state();
    near(moments(t).sre2, std::log2(4. / 3));
    near(moments(State::plus(4)).sre2, 0);
    auto orders = renyi_entropies(t, {.5, 1, 1 + 1e-9, 2, 3});
    near(orders[1], .5);
    near(orders[2], .5, 1e-8);
    near(orders[3], std::log2(4. / 3));
    auto a = fixture(4, 97);
    auto rho = Density::pure(a);
    const auto exact = reference_moments(a);
    for (unsigned threads : {0u, 1u, 2u, 3u, 7u})
        same(moments(a, threads), exact);
    same(moments(rho), exact);
    near(std::accumulate(exact.weight_second.begin(), exact.weight_second.end(), 0.), exact.purity);
    near(std::accumulate(exact.weight_fourth.begin(), exact.weight_fourth.end(), 0.),
         exact.fourth_moment);
    pauli_blocks(a, [&](auto x, const auto &row) {
        for (std::size_t z = 0; z < row.size(); ++z)
            near(row[z], independent_pauli(rho, x, z));
    });
    for (unsigned n = 0; n < 8; ++n) {
        auto a = fixture(n, 65 + n);
        same(moments(a, 3), reference_moments(a));
    }
    auto cliff = a;
    Circuit(4).h(2).cnot(2, 0).rx(3, pi / 2).apply(cliff);
    near(moments(cliff).sre2, exact.sre2);
}
void mixed() {
    auto t = t_state();
    for (double p : {0., .1, .2, .3, .8, 1.}) {
        auto r = Density::pure(t);
        r.depolarize(0, p);
        double u = 1 - p, v = (1 + u * u) / 2, f = (1 + .5 * std::pow(u, 4)) / 2;
        auto m = moments(r);
        near(m.purity, v);
        near(m.fourth_moment, f);
        near(m.witness2, std::log2(v * v * v / f));
        near(robustness(r), std::max(1., std::sqrt(2.) * u));
    }
    auto free = Density::mixture({.5, .5}, {State::zero(1), State::plus(1)});
    check(moments(free).sre2 > 0 && moments(free).witness2 < 0, "free mixture and the witness");
    near(robustness(free), 1);
    auto r = Density::mixture({.37, .63}, {fixture(3, 43), fixture(3, 56)});
    same(moments(r, 3), reference_moments(r));
    near(moments(r).purity, r.purity());
    const auto baseline = moments(r);
    for (double noise : {0., .03, .4, 1.}) {
        auto depolarized = r;
        for (unsigned site = 0; site < r.qubits(); ++site)
            depolarized.depolarize(site, noise);
        same(terminal_depolarization(baseline, noise), reference_moments(depolarized));
    }
    rejects([&] { terminal_depolarization(baseline, 1.01); });
    rejects([&] { terminal_depolarization(Moments{}, .5); });
    pauli_blocks(r, [&](auto x, const auto &row) {
        for (std::size_t z = 0; z < row.size(); ++z)
            near(row[z], independent_pauli(r, x, z));
    });
    auto noisy = r, generic = r;
    double p = .29;
    noisy.amplitude_damp(1, p);
    generic.apply_kraus({1}, {{1, 0, 0, std::sqrt(1 - p)}, {0, std::sqrt(p), 0, 0}});
    same(noisy.elements(), generic.elements());
    auto pure_r = r;
    auto gate = Circuit(3).cnot(2, 0).gates().front();
    pure_r.apply(gate);
    r.apply_kraus({2, 0}, {gate.matrix()});
    same(r.elements(), pure_r.elements());
    auto one = Density::pure(State::basis(1, 1));
    one.amplitude_damp(0, .4);
    near(one.probability(0), .4);
    auto coherent = Density::pure(State::plus(1));
    coherent.dephase(0, .25);
    near(coherent.elements()[1], .375);
    auto identity = Density::maximally_mixed(4);
    near(moments(identity).sre2, 0);
    near(moments(identity).witness2, -8);
}
void tensors() {
    auto s = fixture(4, 8);
    auto m = MPS::from_state(s);
    same(m.state().amplitudes(), s.amplitudes());
    auto r = Density::pure(s);
    same(m.reduced({3, 0}).elements(), r.reduced({3, 0}).elements());
    auto mixed = Density::mixture({.3, .7}, {s, fixture(4, 42)});
    auto op = MPO::from_density(mixed);
    same(op.reduced({2, 0}).elements(), mixed.reduced({2, 0}).elements());
    auto routed = Circuit(4).t(1).cnot(3, 0).rx(2, .19).cnot(0, 2).rz(0, .77);
    routed.apply(s);
    m.apply(routed, {0, 0});
    same(s.amplitudes(), m.state().amplitudes());
    routed.apply(mixed);
    op.apply(routed, {0, 0});
    op.depolarize(2, .16);
    mixed.depolarize(2, .16);
    op.dephase(0, .3);
    mixed.dephase(0, .3);
    op.amplitude_damp(3, .17);
    mixed.amplitude_damp(3, .17);
    same(op.reduced({3, 1, 0}).elements(), mixed.reduced({3, 1, 0}).elements());
    same(op.replica_moments(), moments(mixed));
    auto pure_op = MPO::pure(MPS::from_state(fixture(3, 3)));
    same(pure_op.replica_moments(), moments(fixture(3, 3)));
    auto bell = Circuit(2).h(0).cnot(0, 1);
    auto capped = MPS::product("00");
    near(capped.apply(bell, {1, 0}).discarded_weight_sum, .5);
    near(Density::pure(capped.state()).purity(), 1);
    auto full = MPS::product("00");
    near(full.apply(bell, {2, 0}).discarded_weight_sum, 0);
    auto large = MPS::product(std::string(96, '0'));
    Circuit chain(96);
    chain.h(0);
    for (unsigned q = 1; q < 96; ++q)
        chain.cnot(q - 1, q);
    large.apply(chain, {2, 1e-14});
    near(large.reduced({0, 95}).probability(3), .5);
    same(MPO::pure(large).replica_moments(256), moments(State::zero(1))); // empty replica spectrum
    auto product = MPO::product(std::vector<Density>(96, Density::pure(t_state())));
    near(product.replica_moments(1).sre2, 96 * std::log2(4. / 3), 2e-9);
    rejects([&] { op.replica_moments(1); });
}
void sampling() {
    auto m = MPS::from_state(t_state());
    auto draws = m.sample_paulis(2000, 80);
    std::map<char, unsigned> counts;
    for (const auto &x : draws) {
        ++counts[x.word.front()];
        near(x.log_squared_expectation, x.word == "I" ? 0 : std::log(.5));
    }
    check(counts['Z'] == 0 && std::abs(int(counts['I']) - 1000) < 100 &&
              std::abs(int(counts['X']) - 500) < 90 && std::abs(int(counts['Y']) - 500) < 90,
          "single-qubit Pauli probabilities");
    for (unsigned seed : {21u, 45u, 209u}) {
        auto s = m.sample_sre2(2200, seed);
        near(s.value, std::log2(4. / 3), 6 * s.standard_error + 2e-12);
        auto one = m.sample_sre1(2200, seed);
        near(one.value, .5, 6 * one.standard_error);
    }
    auto a = fixture(3, 14);
    auto ent = MPS::from_state(a);
    auto stats = ent.sample_sre2(4000, 74);
    near(stats.value, moments(a).sre2, 6 * stats.standard_error);
    for (auto sample : ent.sample_paulis(70, 15)) {
        std::size_t x = 0, z = 0;
        for (unsigned q = 0; q < 3; ++q) {
            char c = sample.word[q];
            if (c == 'X' || c == 'Y')
                x |= 1u << q;
            if (c == 'Z' || c == 'Y')
                z |= 1u << q;
        }
        double r = pauli_expectation(a, x, z);
        near(std::exp(sample.log_squared_expectation), r * r);
    }
    auto stabilizer = MPS::product("0011");
    near(stabilizer.bell_magic(24, 17).value, 0);
    const double p[4] = {.5, .25, 0, .25};
    double exact = 0;
    for (unsigned a = 0; a < 4; ++a)
        for (unsigned b = 0; b < 4; ++b)
            for (unsigned c = 0; c < 4; ++c)
                for (unsigned d = 0; d < 4; ++d) {
                    auto x = a ^ b, y = c ^ d;
                    if (((x & 1) * (y >> 1)) ^ ((x >> 1) * (y & 1)))
                        exact += 2 * p[a] * p[b] * p[c] * p[d];
                }
    auto bell = m.bell_magic(2200, 31);
    near(bell.value, exact, 6 * bell.standard_error);
}
double distance(const State &a, const State &b) {
    double n = 0;
    for (std::size_t j = 0; j < a.amplitudes().size(); ++j)
        n += std::norm(a.amplitudes()[j] - b.amplitudes()[j]);
    return std::sqrt(n);
}
void dynamics() {
    double dt = .38;
    auto psi = State::basis(2, 2);
    auto h = xxz_hamiltonian(2);
    auto out = evolve_exact(psi, h, dt);
    near(pauli_expectation(out, 0, 1), std::cos(dt));
    near(moments(out).sre2, -std::log2(1 - std::pow(std::sin(2 * dt), 2) / 4));
    auto trotter = psi;
    xxz_step(2, dt).apply(trotter);
    same(trotter.amplitudes(), out.amplitudes());
    auto a = fixture(4, 57), exact = evolve_exact(a, xxz_hamiltonian(4, 1.3), .4);
    std::vector<double> errors;
    for (unsigned n : {2, 4, 8}) {
        auto evolved = a;
        auto layer = xxz_step(4, .4 / n, 1.3);
        for (unsigned t = 0; t < n; ++t)
            layer.apply(evolved);
        errors.push_back(distance(evolved, exact));
    }
    check(errors[0] / errors[1] > 3.8 && errors[0] / errors[1] < 4.2 && errors[1] / errors[2] > 3.8,
          "second-order convergence");
    auto thermal = gibbs(1, {1, 0, 0, -1}, 1.2);
    near(thermal.probability(0), 1 / (1 + std::exp(2.4)));
    near(gibbs(1, {1, 0, 0, -1}, -1000).probability(0), 1);
}
void optimization() {
    // Independent real-density-matrix LP over a Clifford orbit of 1080 projectors (HiGHS).
    auto generic = [](double t) {
        Amplitudes a(8);
        double norm = 0;
        for (unsigned k = 0; k < 8; ++k) {
            a[k] = {std::cos((k + 1) * (t + .19)), std::sin((k + 2) * (.731 + t))};
            norm += std::norm(a[k]);
        }
        for (auto &z : a)
            z /= std::sqrt(norm);
        return State(std::move(a));
    };
    auto g1 = generic(1), g2 = generic(2);
    near(robustness(Density::pure(g1)), 2.762687416508407, 3e-8);
    near(robustness(Density::pure(g2)), 2.718483835791879, 3e-8);
    near(robustness(Density::mixture({.23, .77}, {g1, g2})), 2.4097071108063752, 3e-8);
    auto encoded = State::zero(3);
    Circuit(3).h(0).t(0).cnot(0, 1).cnot(1, 2).apply(encoded);
    near(robustness(Density::pure(encoded)), std::sqrt(2.), 1e-8);
    auto two = State::zero(2);
    Circuit(2).h(1).t(1).cnot(1, 0).apply(two);
    near(robustness(Density::pure(two)), std::sqrt(2.), 1e-8);
    near(robustness(Density::mixture({.4, .6}, {State::plus(2), State::zero(2)})), 1);
    near(robustness(Density::maximally_mixed(3)), 1);
    near(mana_qutrit({1, 0, 0, 0, 0, 0, 0, 0, 0}), 0);
    near(mana_qutrit({0, 0, 0, 0, .5, -.5, 0, -.5, .5}), std::log2(5. / 3));
    Amplitudes r(81);
    r[0] = 1;
    near(mana_qutrit(r), 0);
}
void review_regressions() {
    // A finite sample can miss the identity Pauli entirely for high magic.
    for (auto n : {8u, 10u}) {
        auto state = fixture(n, 100 + n);
        auto m = MPS::from_state(state);
        double exact = moments(state).sre2;
        for (unsigned seed : {1u, 2u}) {
            auto s = m.sample_sre2(500, seed);
            near(s.value, exact, 5 * s.standard_error + .015);
            check(s.lower_95 <= exact && exact <= s.upper_95,
                  "identity-stratified confidence interval");
        }
    }
    Circuit bell(2);
    bell.h(0).cnot(0, 1);
    for (unsigned cap : {1u, 2u, 3u}) {
        auto op = MPO::pure(MPS::product("00"));
        rejects([&] { op.apply(bell, {cap, 0}); });
        near(op.reduced({0, 1}).probability(0), 1);
    }
    auto valid =
        MPO::from_density(Density::mixture({.9, .1}, {State::zero(2), State::basis(2, 3)}), {1, 0});
    near(valid.reduced({0, 1}).probability(0), 1);
    SiteTensor bad{1, 4, 1, {.5, 1., 0., .5}};
    rejects([&] { MPO({bad}); });
    auto chain = MPO::mixture({.4, .6},
                              {MPS::product(std::string(64, '0')), MPS::product(std::string(64, '1'))});
    near(chain.reduced({0, 63}).probability(3), .6);
    auto st = State::zero(10);
    Circuit cliff(10);
    for (unsigned q = 0; q < 10; ++q)
        cliff.h(q).rz(q, pi / 2);
    for (unsigned q = 1; q < 10; ++q)
        cliff.cnot(q - 1, q);
    cliff.apply(st);
    for (double a : renyi_entropies(st, {.05, .1, .25, .5}))
        near(a, 0, 1e-9);
    rejects([] { renyi_entropies(State::zero(1), {.1}, -2); });
}
void variational() {
    auto op = OperatorMPO::xxz(4);
    auto seed = fixture(4, 29);
    auto h = xxz_hamiltonian(4);
    Complex expected = 0;
    for (unsigned i = 0; i < 16; ++i)
        for (unsigned j = 0; j < 16; ++j)
            expected += std::conj(seed.amplitudes()[i]) * h[i * 16 + j] * seed.amplitudes()[j];
    near(op.expectation(MPS::from_state(seed)), expected);
    auto g = dmrg(op, MPS::product("0000"), {4, 24, 1e-9, {8, 1e-14}});
    near(g.sweep_energies.back(), -(3 + 2 * std::sqrt(3.)) / 4, 1e-8);
    near(op.expectation(g.state), g.sweep_energies.back());
    check(g.max_local_residual < 1e-7, "DMRG Ritz residual");
    auto y = OperatorMPO::pauli_sum({{-1, "YI"}, {-1, "IY"}});
    auto yg = dmrg(y, MPS::product("00"));
    near(y.expectation(yg.state), -2);
    near(pauli_expectation(yg.state.reduced({0}), 1, 1), 1);
    auto single = OperatorMPO::pauli_sum({{2, "I"}, {3, "Z"}});
    near(single.expectation(MPS::product("0")), 5);
    near(OperatorMPO::xxz(1).expectation(MPS::product("0")), 0);
    rejects([] { OperatorMPO::pauli_sum({{1, "Q"}}); });
    rejects([&] { dmrg(op, MPS::product("00")); });
}
void interface_suite() {
    auto tuned = tune_threads(State::plus(3), {1, 2}, 3);
    check(tuned.timings.size() == 2 && (tuned.fastest_threads == 1 || tuned.fastest_threads == 2),
          "measured thread selection");
    rejects([] { tune_threads(Density::maximally_mixed(1), {1, 1}, 3); });
    rejects([] { State({1., 1.}); });
    rejects([] { State::basis(2, 4); });
    rejects([] { Gate({0}, {1, 1, 1, 0}); });
    rejects([] { Gate({0, 0}, {}); });
    rejects([] { Circuit(2).cnot(1, 2); });
    rejects([] { Density::from_matrix(1, {1, 1, 0, 0}); });
    rejects([] { Density::from_matrix(1, {1.1, 0, 0, -.1}); });
    rejects([] { Density::pure(State::zero(1)).apply_kraus({0}, {{1, 0, 0, 0}}); });
    rejects([] { Density::maximally_mixed(2).reduced({1, 1}); });
    rejects([] { moments(State::zero(1)).weight_fourth.at(3); });
    rejects([] { MPS::product("0").sample_sre2(1, 42); });
    rejects([] { robustness(Density::maximally_mixed(4)); });
    rejects([] { mana_qutrit({1.1, 0, 0, 0, -.1, 0, 0, 0, 0}); });
    rejects([] { MPO::product({Density::maximally_mixed(2)}); });
    rejects([] { MPS::product("00").apply(Circuit(2), {1, -.01}); });
    rejects([] { evolve_exact(State::zero(1), {1, 1, 0, 0}, 1); });
    rejects([] { renyi_entropies(State::zero(1), {0}); });
    auto m = MPS::product("01");
    auto original = m.state();
    rejects([&] { m.apply(Circuit(3).h(0)); });
    same(m.state().amplitudes(), original.amplitudes());
}
} // namespace
int main(int argc, char **argv) {
    try {
        if (argc != 2)
            throw std::invalid_argument("expected suite name");
        std::map<std::string, void (*)()> suites = {{"states", states},
                                                    {"pure", pure},
                                                    {"mixed", mixed},
                                                    {"tensors", tensors},
                                                    {"sampling", sampling},
                                                    {"dynamics", dynamics},
                                                    {"optimization", optimization},
                                                    {"review", review_regressions},
                                                    {"variational", variational},
                                                    {"interface", interface_suite}};
        suites.at(argv[1])();
        std::cout << argv[1] << " passed\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
