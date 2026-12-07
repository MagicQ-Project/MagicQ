#include <magicq/magic.hpp>
#include "charge_input.hpp"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <magicq/models.hpp>
#include <random>
#include <vector>
// Finite circuit of Xiao and Ryu, Eqs. (1), (17), (S62)-(S63).
int main(int argc, char **argv) try {
    if (argc != 4 && argc != 5)
        throw std::invalid_argument(
            "usage: magicq_diffusion even_sites xor_draws seed "
            "[periods|odd-sublayers|open-sublayers|deep-open|deep-ring|probe-open|sparse-open]");
    unsigned n = std::stoul(argv[1]);
    auto draws = std::stoull(argv[2]), seed = std::stoull(argv[3]);
    if (n < 4 || n % 2 || n > 24 || draws < 2)
        throw std::invalid_argument("use 4..24 even sites and >=2 draws");
    const std::string clock = argc == 5 ? argv[4] : "periods";
    const bool probe = clock == "probe-open", sparse = clock == "sparse-open";
    const bool deep = clock == "deep-ring" || clock == "deep-open" || sparse || probe;
    const bool odd_only = clock == "odd-sublayers",
               open = clock == "open-sublayers" || clock == "deep-open" || sparse || probe;
    if (!odd_only && !open && !deep && clock != "periods")
        throw std::invalid_argument("unknown clock");
    std::mt19937_64 rng(seed);
    auto eta = magicq::study::initial_charge_field(n, rng);
    auto psi = magicq::State::zero(n);
    double product_mean = 1;
    for (unsigned i = 0; i < n; ++i) {
        double z = 2 * std::clamp(eta[i], -.5, .5), a = std::sqrt((1 + z) / 2),
               b = std::sqrt((1 - z) / 2);
        psi.apply({{i}, {a, -b, b, a}});
        product_mean *= (1 + std::pow(z, 4) + std::pow(2 * a * b, 4)) / 2;
    }
    std::cout << "n,draws,seed,t,fourth,block_se,m2_bits\n" << std::setprecision(15);
    std::vector<unsigned> deep_times{0, 1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64, 80, 96, 128, 160, 192};
    if (probe)
        deep_times = {0, 4};
    if (sparse)
        deep_times = {0, 4, 8, 16, 32, 64, 96, 128, 160, 192};
    const unsigned last = deep ? deep_times.back() : (odd_only ? 9u : 96u);
    for (unsigned layer = 0; layer <= last; ++layer) {
        if (layer)
            for (unsigned i = (layer - 1) % 2; i < n; i += 2) {
                auto gate = magicq::haar_charge_gate(i, (i + 1) % n, rng);
                if (!open || i + 1 < n)
                    psi.apply(gate);
            }
        unsigned t = layer;
        if (deep) {
            if (!std::binary_search(deep_times.begin(), deep_times.end(), layer))
                continue;
        } else if (open) {
            if (layer > 9 && layer != 64 && layer != 80 && layer != 96)
                continue;
        } else if (odd_only) {
            if (layer % 2 == 0)
                continue;
        } else {
            if (layer % 2 != 0)
                continue;
            t = layer / 2;
            if (t > 12 && t != 32 && t != 40 && t != 48)
                continue;
        }
        magicq::BlockMoment m = t ? magicq::sample_fourth_blocks(psi, draws, seed + 104729ULL * t)
                                  : magicq::BlockMoment{product_mean, 0};
        std::cout << n << ',' << draws << ',' << seed << ',' << t << ',' << m.fourth_moment << ','
                  << m.standard_error << ',' << -std::log2(m.fourth_moment) << '\n';
    }
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
