#include <cmath>
#include <iomanip>
#include <iostream>
#include <magicq/magicq.hpp>
int main() {
    using namespace magicq;
    auto t = State::plus(1);
    Circuit(1).t(0).apply(t);
    std::cout << "p,purity,modified_M2_bits,W2_bits,log2_RoM\n" << std::setprecision(12);
    for (unsigned j = 0; j <= 100; ++j) {
        double p = double(j) / 100;
        auto rho = Density::pure(t);
        rho.depolarize(0, p);
        auto m = moments(rho);
        std::cout << p << ',' << m.purity << ',' << m.sre2 << ',' << m.witness2 << ','
                  << std::log2(robustness(rho)) << '\n';
    }
}
