#include <iostream>
#include <magicq/magicq.hpp>
#include <string>

int main() {
    using namespace magicq;
    Circuit bell(2);
    bell.h(0).cnot(0, 1);
    for (std::size_t cap : {1u, 2u}) {
        MPS pair = MPS::product("00");
        EvolutionInfo info = pair.apply(bell, {cap, 0});
        std::cout << "cap " << cap << ": discarded "
                  << info.discarded_weight_sum
                  << ", one-site purity " << pair.reduced({0}).purity()
                  << '\n';
    }

    const unsigned n = 32;              // 2^32 amplitudes if dense
    MPS psi = MPS::product(std::string(n, '0'));
    Circuit encode(n);
    encode.h(0).t(0);
    for (unsigned q = 0; q + 1 < n; ++q)
        encode.cnot(q, q + 1);
    EvolutionInfo info = psi.apply(encode, {8, 1e-14});
    std::cout << n << " sites: largest bond " << info.largest_bond
              << ", discarded " << info.discarded_weight_sum << '\n';

    for (unsigned seed : {1u, 2u, 3u}) {
        Sre2Estimate e = psi.sample_sre2(2000, seed);
        std::cout << "seed " << seed << ": M2 = " << e.value << " +/- "
                  << e.standard_error << "  95% interval ["
                  << e.lower_95 << ", " << e.upper_95 << "]\n";
    }
    std::cout << "replica M2 = "
              << MPO::pure(psi).replica_moments().sre2 << '\n';
}
