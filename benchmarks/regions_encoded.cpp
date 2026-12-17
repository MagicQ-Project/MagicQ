// Complete oracle on all masks of crossed, encoded T pairs. No sparsity shortcuts.
// Build against the same Release library as regions_dense.cpp.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <magicq/magicq.hpp>
#include <stdexcept>
#include <vector>

using namespace magicq;

int main(int argc, char **argv) try {
    if (argc != 3)
        throw std::invalid_argument("regions_encoded pairs threads");
    const auto pairs = std::stoul(argv[1]), threads = std::stoul(argv[2]);
    if (!pairs || pairs > 10 || !threads || threads > 64)
        throw std::invalid_argument("use 1 to 10 pairs and 1 to 64 workers");
    const unsigned n = 2 * pairs;
    const std::size_t d = std::size_t{1} << n;
    auto psi = State::zero(n);
    Circuit gates(n);
    for (unsigned j = 0; j < pairs; ++j)
        gates.h(j).t(j).cnot(j, j + pairs);
    gates.apply(psi);
    using Clock = std::chrono::steady_clock;
    auto t = Clock::now();
    auto table = support_moments(psi, threads, d * threads);
    const auto build = std::chrono::duration<double>(Clock::now() - t).count();
    std::cout << "n,threads,profile,masks,table_s,query_s,max_abs_error,global_purity,global_fourth\n"
              << std::setprecision(17);
    for (int profile = 0; profile < 2; ++profile) {
        std::vector<double> p(n);
        for (unsigned j = 0; j < n; ++j)
            p[j] = profile ? ((7 * j + 3) % 11) / 32. : 0.;
        t = Clock::now();
        auto all = table.moments(p);
        const auto query = std::chrono::duration<double>(Clock::now() - t).count();
        if (all.size() != d)
            throw std::runtime_error("missing masks");
        double err = 0;
        for (std::size_t mask = 0; mask < d; ++mask) {
            double purity = 1, fourth = 1;
            for (unsigned j = 0; j < pairs; ++j) {
                const unsigned k = j + pairs;
                const int sites = ((mask >> j) & 1) + ((mask >> k) & 1);
                if (sites == 1) {
                    purity *= .5;
                    fourth *= .5;
                } else if (sites == 2) {
                    const double q = (1 - p[j]) * (1 - p[k]);
                    purity *= (1 + 3 * q * q) / 4;
                    fourth *= (1 + 2 * q * q * q * q) / 4;
                }
            }
            const auto &a = all[mask];
            const auto s = std::log2(purity / fourth);
            for (double v : {a.purity - purity, a.fourth_moment - fourth, a.sre2 - s,
                             a.witness2 - (s + 2 * std::log2(purity))}) {
                if (!(std::abs(v) <= 1e-10))
                    throw std::runtime_error("analytic check failed");
                err = std::max(err, std::abs(v));
            }
        }
        std::cout << n << ',' << threads << ',' << profile << ',' << d << ',' << build << ','
                  << query << ',' << err << ',' << all.back().purity << ','
                  << all.back().fourth_moment << std::endl;
    }
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
