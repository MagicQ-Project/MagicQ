#include "magic/fourth_tuning.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <magicq/magic.hpp>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

using namespace magicq;

namespace {
State make_state(unsigned n, bool real, std::mt19937_64 &rng) {
    Amplitudes v(std::size_t(1) << n);
    std::normal_distribution<double> normal;
    double sq = 0;
    for (auto &z : v) {
        z = {normal(rng), real ? 0. : normal(rng)};
        sq += std::norm(z);
    }
    for (auto &z : v)
        z /= std::sqrt(sq);
    return State(std::move(v));
}
void close(double actual, double expected, const char *label) {
    if (!std::isfinite(actual) || std::abs(actual - expected) > 3.e-12 * std::abs(expected))
        throw std::runtime_error(label);
}
template <class S> void compare(const S &s) {
    const double exact =
        s.qubits() <= 5 ? reference_moments(s).fourth_moment : moments(s).fourth_moment;
    const double actual = fourth_moment(s);
    close(actual, exact, "scalar versus Pauli moment");
    for (unsigned nthreads : {0u, 2u, 4u}) {
        if (fourth_moment(s, nthreads) != actual)
            throw std::runtime_error("scalar result depends on worker count");
    }
    for (auto radix : {1u, 2u, 3u})
        for (std::size_t block : {0u, 19u, 128u, 1024u}) {
            double v = detail::fourth_moment_tuned(s, 1, {radix, block});
            close(v, exact, "radix or block changed scalar result");
        }
}
void sampled_shuffle() {
    std::mt19937_64 init(1011);
    auto s = make_state(7, false, init);
    const auto d = s.amplitudes().size();
    std::vector<double> sums(d);
    pauli_blocks(s, [&](auto x, const auto &row) {
        for (double v : row)
            sums[x] += v * v * v * v;
    });
    constexpr std::uint64_t seed = 1309;
    for (std::size_t count : {2u, 5u, 14u, 16u, 64u, 126u}) {
        std::mt19937_64 rng(seed);
        std::vector<std::size_t> masks(d - 1);
        std::iota(masks.begin(), masks.end(), 1);
        double sum = 0;
        for (std::size_t k = 0; k < count; ++k) {
            std::uniform_int_distribution<std::size_t> pick(k, d - 2);
            std::swap(masks[k], masks[pick(rng)]);
            sum += sums[masks[k]];
        }
        close(sample_fourth_blocks(s, count, seed).fourth_moment, (sums[0] + (d - 1) * sum / count) / d,
              "sampled masks differ from the seeded full Fisher-Yates shuffle");
    }
}
} // namespace

int main() try {
    std::mt19937_64 rng(9001);
    for (unsigned n : {1u, 2u, 3u, 4u, 5u, 7u, 9u}) {
        for (bool real : {false, true}) {
            auto a = make_state(n, real, rng);
            compare(a);
            auto rho = Density::mixture({.37, .63}, {a, make_state(n, real, rng)});
            compare(rho);
        }
    }
    close(fourth_moment(State::zero(12)), 1., "large real stabilizer");
    auto v = State::plus(8);
    Circuit(8).t(3).apply(v);
    close(fourth_moment(v), .75, "known magic state");
    for (unsigned n : {1u, 6u})
        close(fourth_moment(Density::maximally_mixed(n)), std::ldexp(1., -int(n)), "mixed identity");
    sampled_shuffle();
    std::cout << "passed scalar and partial-mask tests\n";
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
