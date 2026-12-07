#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <magicq/magicq.hpp>
#include <random>
#include <string>
namespace {
using Clock = std::chrono::steady_clock;
unsigned integer(const char *v) {
    std::string s(v);
    std::size_t pos = 0;
    auto x = std::stoul(s, &pos);
    if (s.empty() || s.front() == '-' || pos != s.size() || x > 1000)
        throw std::invalid_argument("invalid integer");
    return static_cast<unsigned>(x);
}
} // namespace
int main(int argc, char **argv) {
    try {
        unsigned n = argc > 1 ? integer(argv[1]) : 10, threads = argc > 2 ? integer(argv[2]) : 1,
                 reps = argc > 3 ? integer(argv[3]) : 3;
        if (argc > 4 || n < 1 || n > 24 || threads < 1 || reps < 1)
            throw std::invalid_argument(
                "usage: magicq_bench qubits[1..24] threads[1..1000] repetitions[1..1000]");
        std::mt19937_64 rng(41);
        std::normal_distribution<double> normal;
        magicq::Amplitudes a(std::size_t{1} << n);
        double norm = 0;
        for (auto &z : a) {
            z = {normal(rng), normal(rng)};
            norm += std::norm(z);
        }
        for (auto &z : a)
            z /= std::sqrt(norm);
        magicq::State psi(std::move(a));
        std::cout << "qubits,threads,repeat,seconds,M2_bits\n";
        for (unsigned k = 0; k < reps; ++k) {
            auto from = Clock::now();
            auto m = magicq::moments(psi, threads);
            double elapsed = std::chrono::duration<double>(Clock::now() - from).count();
            std::cout << n << ',' << threads << ',' << k << ',' << std::setprecision(12) << elapsed
                      << ',' << m.sre2 << '\n';
        }
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
