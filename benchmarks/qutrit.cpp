// Compare two public ways to compute the same pure-state Gross-Wigner mana.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <magicq/magicq.hpp>
#include <random>
#include <stdexcept>
#include <string>

namespace {
using namespace magicq;
using Clock = std::chrono::steady_clock;

Amplitudes fixture(std::size_t d, std::uint64_t seed) {
    std::mt19937_64 rng(seed);
    auto draw = [&] { return std::ldexp(static_cast<double>(rng() >> 11), -52) - 1.; };
    Amplitudes psi(d);
    double norm = 0.;
    for (auto &a : psi) {
        a = {draw(), draw()};
        norm += std::norm(a);
    }
    for (auto &a : psi)
        a /= std::sqrt(norm);
    return psi;
}

double from_projector(const Amplitudes &psi) {
    const auto d = psi.size();
    Amplitudes rho(d * d);
    for (std::size_t row = 0; row < d; ++row)
        for (std::size_t col = 0; col < d; ++col)
            rho[row * d + col] = psi[row] * std::conj(psi[col]);
    return mana_qutrit(rho);
}

void measure(unsigned m, unsigned rounds) {
    std::size_t d = 1;
    for (unsigned j = 0; j < m; ++j)
        d *= 3;
    const auto seed = 38011 + m;
    const auto psi = fixture(d, seed);
    using Method = double (*)(const Amplitudes &);
    const Method methods[] = {mana_qutrit_state, from_projector};
    const char *labels[] = {"amplitudes", "via_density"};
    unsigned batch[2];
    const double expected = mana_qutrit_state(psi);
    for (unsigned route = 0; route < 2; ++route) {
        const auto start = Clock::now();
        const double value = methods[route](psi);
        const auto elapsed = std::chrono::duration<double>(Clock::now() - start).count();
        if (std::abs(value - expected) > 5e-10)
            throw std::runtime_error("the two qutrit representations disagree");
        batch[route] = static_cast<unsigned>(std::clamp(.01 / std::max(elapsed, 1e-9), 1., 256.));
    }
    for (unsigned repeat = 1; repeat <= rounds; ++repeat) {
        for (unsigned offset = 0; offset < 2; ++offset) {
            const auto route = (repeat + offset) % 2;
            double total = 0;
            const auto start = Clock::now();
            for (unsigned k = 0; k < batch[route]; ++k)
                total += methods[route](psi);
            const double seconds = std::chrono::duration<double>(Clock::now() - start).count();
            const double value = total / batch[route];
            if (std::abs(value - expected) > 5e-10)
                throw std::runtime_error("timed call returned a different mana");
            std::cout << m << ',' << d << ',' << seed << ',' << labels[route] << ',' << repeat << ','
                      << batch[route] << ',' << seconds / batch[route] << ',' << value << '\n';
        }
    }
}
} // namespace

int main(int argc, char **argv) try {
    unsigned largest = argc > 1 ? std::stoul(argv[1]) : 6;
    unsigned repeats = argc > 2 ? std::stoul(argv[2]) : 7;
    if (argc > 3 || largest < 1 || largest > 7 || repeats < 1 || repeats > 100)
        throw std::invalid_argument("usage: magicq_qutrit_bench [max_qutrits 1..7] [repeats 1..100]");
    std::cout << std::setprecision(17)
              << "qutrits,dimension,seed,representation,repeat,batch,seconds,mana_bits\n";
    for (unsigned m = 1; m <= largest; ++m)
        measure(m, repeats);
} catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
}
