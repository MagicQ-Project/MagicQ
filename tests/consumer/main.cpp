#include <cmath>
#include <iostream>
#include <magicq/magicq.hpp>

int main() {
    using namespace magicq;
    State psi = State::zero(1);
    Circuit(1).h(0).t(0).apply(psi); // T|+>
    std::cout << "<X> = " << pauli_expectation(psi, 1, 0) << '\n'
              << "M2 = " << moments(psi).sre2 << " bits\n";

    Density rho = Density::pure(psi);
    rho.depolarize(0, 0.2);
    std::cout << "log2 RoM = " << std::log2(robustness(rho)) << '\n'
              << "W2 = " << moments(rho).witness2 << " bits\n";
    const auto bell = mixed_bell_magic(rho);
    if (std::abs(bell.purity - .82) > 1e-12 || std::abs(bell.corrected.raw - .475907) > 1e-6)
        return 1;
    const double a = 1 / std::sqrt(2.);
    if (std::abs(mana_qutrit_state({0., a, -a}) - std::log2(5. / 3)) > 1e-12)
        return 1;
}
