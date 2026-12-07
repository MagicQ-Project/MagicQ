// Exact open-chain two-sublayer control for Xiao & Ryu, arXiv:2606.13606v1.
// Integer-replica contraction follows the Pauli fourth moment of Haug & Piroli,
// Phys. Rev. B 107, 035148. Computed rows contain no digitized inputs.
#include "charge_input.hpp"
#include <iomanip>
#include <iostream>
#include <limits>
#include <magicq/models.hpp>
#include <magicq/tensor_networks.hpp>

int main(int argc, char **argv) try {
    using namespace magicq;
    if (argc != 3)
        throw std::invalid_argument("usage: magicq_shallow_magic even_sites seed");
    unsigned n = std::stoul(argv[1]);
    if (n < 4 || n > 256 || n % 2)
        throw std::invalid_argument("use 4..256 even sites");
    std::uint64_t seed = std::stoull(argv[2]);
    std::mt19937_64 rng(seed);
    auto eta = study::initial_charge_field(n, rng);
    MPS psi = MPS::product(std::string(n, '0'));
    Circuit prepare(n);
    for (unsigned i = 0; i < n; ++i) {
        double z = 2 * std::clamp(eta[i], -.5, .5);
        double a = std::sqrt((1 + z) / 2), b = std::sqrt((1 - z) / 2);
        prepare.add({{i}, {a, -b, b, a}});
    }
    psi.apply(prepare, {0, 0});
    std::cout << "n,seed,sublayer,bond,discarded,purity,m2_bits,dense_m2_bits\n"
              << std::setprecision(16);
    for (unsigned k = 0; k <= 2; ++k) {
        EvolutionInfo info;
        if (k) {
            Circuit layer(n);
            for (unsigned i = (k - 1) % 2; i < n; i += 2) {
                auto g = haar_charge_gate(i, (i + 1) % n, rng);
                if (i + 1 < n)
                    layer.add(std::move(g)); // consume the wrap gate without applying it
            }
            info = psi.apply(layer, {0, 0});
        }
        auto m = MPO::pure(psi).replica_moments();
        double dense = std::numeric_limits<double>::quiet_NaN();
        if (n <= 8) {
            dense = moments(psi.state()).sre2;
            if (std::abs(dense - m.sre2) > 1e-9)
                throw std::runtime_error("dense and replica moments disagree");
        }
        std::size_t bond = 1;
        for (const auto &s : psi.tensors())
            bond = std::max(bond, s.right);
        std::cout << n << ',' << seed << ',' << k << ',' << bond << ',' << info.discarded_weight_sum
                  << ',' << m.purity << ',' << m.sre2 << ',' << dense << '\n';
    }
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
