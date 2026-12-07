#include <iostream>
#include <magicq/magicq.hpp>
int main() {
    using namespace magicq;
    constexpr unsigned n = 16;
    auto plus = MPS::product(std::string(n, '0'));
    Circuit encode(n);
    encode.h(0).t(0);
    for (unsigned q = 1; q < n; ++q)
        encode.cnot(q - 1, q);
    plus.apply(encode, {4, 1e-13});
    auto minus = plus;
    minus.apply(Circuit(n).rz(0, 3.14159265358979323846));
    auto ensemble = MPO::mixture({.5, .5}, {plus, minus});
    auto sample = plus.sample_sre2(500, 7);
    std::cout << "pure trajectory M2 = " << sample.value << " +/- " << sample.standard_error
              << " bits, conservative 95% interval [" << sample.lower_95 << ", " << sample.upper_95
              << "]\n";
    auto unconditional = ensemble.replica_moments();
    std::cout << "unconditioned purity = " << unconditional.purity
              << "  W2 = " << unconditional.witness2 << " bits\n";
    auto small = ensemble.reduced({0, 15});
    std::cout << "two-site robustness = " << robustness(small) << '\n';
}
