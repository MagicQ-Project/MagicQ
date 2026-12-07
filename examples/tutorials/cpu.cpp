#include <cmath>
#include <iostream>
#include <magicq/magicq.hpp>
#include <random>

// Structureless test state. Raw generator bits keep it identical on
// every compiler; each component is uniform in [-1, 1).
magicq::State random_state(unsigned n, unsigned seed) {
    std::mt19937_64 rng(seed);
    auto draw = [&] { return std::ldexp(double(rng() >> 11), -52) - 1; };
    magicq::Amplitudes a(std::size_t{1} << n);
    double norm = 0;
    for (auto &z : a) {
        z = {draw(), draw()};
        norm += std::norm(z);
    }
    for (auto &z : a)
        z /= std::sqrt(norm);
    return magicq::State(std::move(a));
}

int main() {
    using namespace magicq;
    for (unsigned n : {8u, 10u, 12u}) {
        const State psi = random_state(n, 1);
        const double one = moments(psi, 1).sre2;
        const double four = moments(psi, 4).sre2;
        const ThreadTuning tuned = tune_threads(psi, {1, 4});
        std::cout << "n=" << n << "  M2=" << one
                  << "  threads change M2 by " << std::abs(four - one)
                  << "\n   median ms: 1 thread "
                  << 1e3 * tuned.timings[0].median_seconds
                  << ", 4 threads "
                  << 1e3 * tuned.timings[1].median_seconds
                  << ", fastest: " << tuned.fastest_threads << '\n';
    }
}
