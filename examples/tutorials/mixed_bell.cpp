// Haug and Kim, doi:10.1103/PRXQuantum.4.010301, Eqs. (8) and (9).
#include <cmath>
#include <iomanip>
#include <iostream>
#include <magicq/magicq.hpp>

int main() {
    using namespace magicq;
    const State zero = State::zero(1);
    const State one = State::basis(1, 1);
    State t = State::plus(1);
    Circuit(1).t(0).apply(t);
    Density noisy = Density::pure(t);
    noisy.depolarize(0, 0.2);
    auto report = [](const char *name, const Density &rho) {
        const auto value = mixed_bell_magic(rho);
        std::cout << name << "  " << value.purity << "  " << value.bell.raw << "  "
                  << value.corrected.raw << "  " << value.corrected.additive << "  "
                  << std::log2(robustness(rho)) << '\n';
    };
    std::cout << std::fixed << std::setprecision(6);
    std::cout << "state  purity  B  B_m  B_am(bits)  log2_R\n";
    report("T", Density::pure(t));
    report("noisy T", noisy);
    report("3:1 Z mixture", Density::mixture({.75, .25}, {zero, one}));
    report("maximally mixed", Density::maximally_mixed(1));
}
