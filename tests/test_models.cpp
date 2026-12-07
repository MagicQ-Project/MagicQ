#include <magicq/magic.hpp>
#include <cmath>
#include <iostream>
#include <magicq/models.hpp>
#include <numeric>
#include <stdexcept>
using namespace magicq;
void check(bool value, const char *what) {
    if (!value)
        throw std::runtime_error(what);
}
State tilt_bits(const std::string &bits, double theta) {
    auto s = State::zero(unsigned(bits.size()));
    double c = std::cos(theta / 2), v = std::sin(theta / 2);
    for (unsigned i = 0; i < bits.size(); ++i) {
        if (bits[i] == '1')
            Circuit(s.qubits()).x(i).apply(s);
        s.apply({{i}, {c, -v, v, c}});
    }
    return s;
}
State ising_reference(unsigned n, double h) {
    auto dim = std::size_t(1) << n;
    Amplitudes a(dim, 1 / std::sqrt(double(dim))), next(dim);
    for (int step = 0; step < 1000; ++step) {
        double norm = 0;
        for (std::size_t b = 0; b < dim; ++b) {
            double diag = n * (1 + h) + 1;
            for (unsigned i = 0; i < n; ++i)
                diag += ((b >> i) ^ (b >> ((i + 1) % n))) & 1 ? -1. : 1.;
            next[b] = diag * a[b];
            for (unsigned i = 0; i < n; ++i)
                next[b] += h * a[b ^ (std::size_t(1) << i)];
            norm += std::norm(next[b]);
        }
        for (auto &z : next)
            z /= std::sqrt(norm);
        a.swap(next);
    }
    return State(std::move(a));
}
void replicas() {
    double theta = .9;
    auto input = tilt_bits("0101", theta);
    EdgeReplica replica(4, 64);
    replica.twirl(3, 0);
    replica.twirl(1, 3);
    auto expected = replica.purities("0101", theta);
    std::mt19937_64 rng(98);
    double sum = 0, coh = 0, ss = 0, cc = 0;
    constexpr unsigned shots = 6000;
    for (unsigned i = 0; i < shots; ++i) {
        auto state = input;
        // The boundary propagates backwards, so Schrödinger gates occur in reverse order.
        state.apply(haar_charge_gate(1, 3, rng));
        state.apply(haar_charge_gate(3, 0, rng));
        auto reduced = Density::pure(state).reduced({0, 1});
        double p = reduced.purity(), c = 0;
        int charge[] = {0, 1, 1, 2};
        for (int a = 0; a < 4; ++a)
            for (int b = 0; b < 4; ++b)
                if (charge[a] != charge[b])
                    c += std::norm(reduced.elements()[4 * a + b]);
        sum += p;
        coh += c;
        ss += p * p;
        cc += c * c;
    }
    auto compatible = [&](double v, double s, double s2) {
        double mean = s / shots, se = std::sqrt((s2 / shots - mean * mean) / (shots - 1));
        return std::abs(mean - v) < 6 * se + 1.e-10;
    };
    check(compatible(expected.first, sum, ss) && compatible(expected.second, coh, cc),
          "two-copy twirl disagrees with dense Haar trajectories");
    EdgeReplica pair(2, 8);
    auto before = pair.purities("01", theta);
    pair.twirl(0, 1);
    check(std::abs(pair.purities("01", theta).second - before.second) < 1.e-14,
          "whole subsystem charge invariance");
    auto charge_profile = diffusive_charge_kernel(1024, 256);
    check(std::abs(charge_profile[0].fourth - 0.2) < 1.e-13, "uniform initial fourth moment");
    check(std::abs(charge_profile.back().mass - 1) < 1.e-12,
          "charge propagation conserves normalization");
    check(std::abs(charge_profile[128].fourth / charge_profile[256].fourth - 2) < 0.03,
          "diffusive fourth-moment scaling");
    auto onset = annealed_brickwork_onset();
    check(std::abs(onset[0] - std::log2(1.25)) < 1.e-11, "Haar product density");
    auto spin = [&]() {
        std::normal_distribution<double> draw;
        Amplitudes z(2);
        double norm = 0;
        for (auto &a : z) {
            a = {draw(rng), draw(rng)};
            norm += std::norm(a);
        }
        for (auto &a : z)
            a /= std::sqrt(norm);
        return z;
    };
    double m = 0, v = 0;
    for (unsigned i = 1; i <= 10000; ++i) {
        auto a = spin(), b = spin();
        State s({a[0] * b[0], a[1] * b[0], a[0] * b[1], a[1] * b[1]});
        s.apply(haar_charge_gate(0, 1, rng));
        auto value = reference_moments(s).fourth_moment;
        double d = value - m;
        m += d / i;
        v += d * (value - m);
    }
    check(std::abs(std::exp2(-2 * onset[1]) - m) < 6 * std::sqrt(v / (10000. * 9999)),
          "four-copy twirl independent pair check");
}
void estimates() {
    for (double field : {.5, 1., 1.7}) {
        auto s = ising_reference(6, field);
        auto exact = moments(s).fourth_moment;
        auto estimate = ising_ring_moment(6, field, 60000, 91);
        check(std::abs(estimate.mean - exact) < 6 * estimate.standard_error,
              "Gaussian ring versus exact spin ground state");
        auto blocks = sample_fourth_blocks(s, 63, 12);
        check(std::abs(blocks.fourth_moment - exact) < 1.e-12 && blocks.standard_error == 0,
              "full XOR sampling");
        double average = 0;
        for (unsigned j = 0; j < 4000; ++j)
            average += sample_fourth_blocks(s, 12, 6000 + j).fourth_moment / 4000.;
        check(std::abs(average - exact) < .008, "unbiased partial XOR families");
    }
    auto h0 = ising_ring_moment(20, 0., 1000, 33);
    check(std::abs(h0.mean - 1) < 1.e-12, "Ising ferromagnetic stabilizer");
}
int main(int argc, char **argv) try {
    if (argc != 2)
        throw std::invalid_argument("expected suite");
    std::string suite = argv[1];
    if (suite == "replicas")
        replicas();
    else if (suite == "estimators")
        estimates();
    else
        throw std::invalid_argument("unknown suite");
    std::cout << "passed " << suite << '\n';
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
