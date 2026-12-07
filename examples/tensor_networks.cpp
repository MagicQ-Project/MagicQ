#include <iostream>
#include <magicq/magicq.hpp>
int main() {
    using namespace magicq;
    Circuit bell(2);
    bell.h(0).cnot(0, 1);
    for (std::size_t cap : {1u, 2u}) {
        auto psi = MPS::product("00");
        auto info = psi.apply(bell, {cap, 0});
        std::cout << "bond cap=" << cap << " discarded=" << info.discarded_weight_sum
                  << " local purity=" << psi.reduced({0}).purity() << '\n';
    }
    auto psi = MPS::product(std::string(32, '0'));
    Circuit spread(32);
    spread.h(0).t(0);
    for (unsigned q = 0; q < 31; ++q)
        spread.cnot(q, q + 1);
    psi.apply(spread, {8, 1e-14});
    for (unsigned seed : {17u, 29u}) {
        const auto estimate = psi.sample_sre2(160, seed);
        std::cout << "seed=" << seed << " sampled M2=" << estimate.value << " +/- "
                  << estimate.standard_error << " bits\n";
    }
    std::cout << "replica M2=" << MPO::pure(psi).replica_moments().sre2 << '\n';
}
