#include <cmath>
#include <iomanip>
#include <iostream>
#include <magicq/magicq.hpp>
int main() {
    using namespace magicq;
    auto t = State::plus(1);
    Circuit(1).t(0).apply(t);
    auto zero = Density::pure(State::zero(1));
    Circuit encode(12);
    for (unsigned q = 0; q < 11; ++q)
        encode.cnot(q, q + 1);
    std::cout << "p,logical_log2_RoM,chain_W2,two_site_log2_RoM\n";
    for (double p : {0., 0.1, 0.2, 1 - 1 / std::sqrt(2.), 0.5, 1.}) {
        auto rho = Density::pure(t);
        rho.depolarize(0, p);
        std::vector<Density> sites(12, zero);
        sites[0] = rho;
        auto chain = MPO::product(sites);
        chain.apply(encode, {8, 1e-14});
        auto w = chain.replica_moments();
        auto local = chain.reduced({0, 11});
        // Encoding and decoding are Clifford operations with free ancillas.
        std::cout << std::setprecision(8) << p << ',' << std::log2(robustness(rho)) << ',' << w.witness2
                  << ',' << std::log2(robustness(local)) << '\n';
    }
    auto zt = t;
    Circuit(1).rz(0, std::acos(-1.0)).apply(zt);
    auto unconditioned = Density::mixture({0.5, 0.5}, {t, zt});
    std::cout << "unconditioned log2 RoM=" << std::log2(robustness(unconditioned))
              << " trajectory mean log2 RoM="
              << (std::log2(robustness(Density::pure(t))) + std::log2(robustness(Density::pure(zt)))) /
                     2
              << '\n';
}
