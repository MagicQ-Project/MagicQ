// Lami and Collura, PRL 131, 180401, Figs. 3(a) and 4. Units are nats per site.
#include "ising_preparation.hpp"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <magicq/magicq.hpp>
#include <random>
#include <stdexcept>

using namespace magicq;
namespace {
const double pi = std::acos(-1.0);
using magicq_paper::Preparation;
using magicq_paper::ground_chain;

Preparation phase_chain(unsigned n, double phi_pi, unsigned depth, Truncation trunc,
                        std::uint64_t seed, bool brickwork) {
    Preparation p{MPS::product(std::string(n, '0'))};
    Circuit c(n);
    for (unsigned j = 0; j < n; ++j)
        c.h(j).rz(j, pi * phi_pi);
    // One precise sparse local circuit ensemble. The exact curve is invariant under any dressing.
    std::mt19937_64 rng(seed);
    if (brickwork) {
        // Lami and Collura use Clifford generators and depth N. Their random
        // ensemble is not fully specified. The reproducible distribution here
        // uses independent I/H/S gates, then disjoint, randomly oriented CNOTs.
        for (unsigned layer = 0; layer < depth; ++layer) {
            for (unsigned q = 0; q < n; ++q) {
                const auto single = rng() % 3;
                if (single == 1)
                    c.h(q);
                else if (single == 2)
                    c.s(q);
            }
            for (unsigned q = layer % 2; q + 1 < n; q += 2) {
                const auto pair = rng() & 3u;
                if (pair == 1)
                    c.cnot(q, q + 1);
                else if (pair == 2)
                    c.cnot(q + 1, q);
            }
        }
        p.discarded = p.psi.apply(c, trunc).discarded_weight_sum;
        return p;
    }
    std::uniform_int_distribution<unsigned> site(0, n - 1), bond(0, n - 2), gate(0, 3);
    for (unsigned t = 0; t < depth; ++t) {
        for (unsigned k = 0; k < (n + 15) / 16; ++k) {
            switch (gate(rng)) {
            case 0:
                break;
            case 1:
                c.rz(site(rng), pi / 2);
                break;
            case 2:
                c.h(site(rng));
                break;
            case 3: {
                unsigned j = bond(rng);
                if (rng() & 1)
                    c.cnot(j, j + 1);
                else
                    c.cnot(j + 1, j);
                break;
            }
            }
        }
    }
    p.discarded = p.psi.apply(c, trunc).discarded_weight_sum;
    return p;
}

} // namespace
int main(int argc, char **argv) try {
    if (argc != 8 && argc != 9)
        throw std::invalid_argument(
            "usage: magicq_mps_magic phase|brickwork|ising sites phi_over_pi|h shots bond cutoff seed [depth]");
    std::string mode = argv[1];
    unsigned n = std::stoul(argv[2]), cap = std::stoul(argv[5]);
    double value = std::stod(argv[3]), cutoff = std::stod(argv[6]);
    std::size_t shots = std::stoull(argv[4]);
    std::uint64_t seed = std::stoull(argv[7]);
    unsigned depth = argc == 9 ? std::stoul(argv[8]) : n;
    if (n < 2 || n > 256 || !std::isfinite(value) || shots < 2 || cap == 0 || !std::isfinite(cutoff) ||
        cutoff < 0 || cutoff >= 1 || (mode != "phase" && mode != "brickwork" && mode != "ising") ||
        (mode == "ising" && (n % 2 || value < 0 || argc == 9)))
        throw std::invalid_argument(
            "invalid experiment parameters; use an even ring with nonnegative field for Ising");
    const bool phase = mode != "ising";
    Preparation p = phase ? phase_chain(n, value, depth, {cap, cutoff}, seed, mode == "brickwork")
                          : ground_chain(n, value, {cap, cutoff}, seed);
    const auto m1 = p.psi.sample_sre1(shots, seed + 101);
    const auto m2 = p.psi.sample_sre2(shots, seed + 211);
    std::size_t peak = 1;
    for (const auto &a : p.psi.tensors())
        peak = std::max(peak, a.right);
    double exact1 = std::numeric_limits<double>::quiet_NaN(), exact2 = exact1;
    if (phase) {
        double c = std::pow(std::cos(pi * value), 2), s = std::pow(std::sin(pi * value), 2);
        auto term = [](double v) { return v > 0 ? v * std::log(v) : 0.; };
        exact1 = -.5 * (term(s) + term(c));
        exact2 = -std::log((1 + c * c + s * s) / 2);
    } else if (n <= 10) {
        const auto exact = renyi_entropies(p.psi.state(), {1., 2.});
        exact1 = exact[0] * std::log(2.) / n;
        exact2 = exact[1] * std::log(2.) / n;
    }
    const double density = std::log(2.) / n;
    std::cout
        << "mode,n,parameter,shots,cap,cutoff,seed,depth,bond,discarded,energy,exact_energy,parity,"
           "sweeps,residual,converged,m1,m1_se,m2,m2_se,m2_lower95,m2_upper95,exact_m1,exact_m2\n"
        << std::setprecision(16) << mode << ',' << n << ',' << value << ',' << shots << ',' << cap
        << ',' << cutoff << ',' << seed << ',' << (phase ? depth : 0) << ',' << peak << ','
        << p.discarded << ',' << p.energy << ',' << p.exact_energy << ',' << p.parity << ',' << p.sweeps
        << ',' << p.residual << ',' << p.converged << ',' << density * m1.value << ','
        << density * m1.standard_error << ',' << density * m2.value << ','
        << density * m2.standard_error << ',' << density * m2.lower_95 << ',' << density * m2.upper_95
        << ',' << exact1 << ',' << exact2 << '\n';
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
