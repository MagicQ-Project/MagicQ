#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <magicq/magicq.hpp>
#include <stdexcept>
namespace {
using Clock = std::chrono::steady_clock;
double seconds(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double>(b - a).count();
}
} // namespace
int main() {
    try {
        using namespace magicq;
        std::cout << "sites,repeat,shots,product_replica_seconds,encode_seconds,replica_seconds,"
                     "sampling_seconds,W2_bits,sampled_M2_bits,stderr_bits\n"
                  << std::setprecision(12);
        auto t = State::plus(1);
        Circuit(1).t(0).apply(t);
        auto rho = Density::pure(t);
        rho.depolarize(0, .2);
        const double expected = moments(rho).witness2;
        for (unsigned n : {16, 32, 64, 96}) {
            Circuit spread(n), prepare(n);
            prepare.h(0).t(0);
            for (unsigned q = 1; q < n; ++q) {
                spread.cnot(q - 1, q);
                prepare.cnot(q - 1, q);
            }
            auto psi = MPS::product(std::string(n, '0'));
            psi.apply(prepare, {4, 1e-13});
            std::vector<Density> factors(n, Density::pure(State::zero(1)));
            factors[0] = rho;
            for (unsigned r = 0; r <= 5; ++r) {
                auto op = MPO::product(factors);
                auto product_start = Clock::now();
                Moments product{};
                for (unsigned k = 0; k < 32; ++k)
                    product = op.replica_moments();
                auto start = Clock::now();
                if (std::abs(product.witness2 - expected) > 1e-9)
                    throw std::runtime_error("product witness disagreement");
                op.apply(spread, {4, 1e-13});
                auto encoded = Clock::now();
                auto w = op.replica_moments();
                auto contracted = Clock::now();
                auto sampled = psi.sample_sre2(128, 47 + r);
                auto end = Clock::now();
                if (std::abs(w.witness2 - expected) > 1e-9)
                    throw std::runtime_error("encoded witness disagreement");
                if (r)
                    std::cout << n << ',' << r << ",128," << seconds(product_start, start) / 32 << ','
                              << seconds(start, encoded) << ',' << seconds(encoded, contracted) << ','
                              << seconds(contracted, end) << ',' << w.witness2 << ',' << sampled.value
                              << ',' << sampled.standard_error << '\n';
            }
        }
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
