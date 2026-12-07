#include <cmath>
#include <iostream>
#include <magicq/magicq.hpp>

int main() {
    using namespace magicq;
    State psi = State::zero(1);
    Circuit(1).h(0).t(0).apply(psi);            // prepare T|+>
    std::cout << "<X>      = " << pauli_expectation(psi, 1, 0) << '\n'
              << "M2       = " << moments(psi).sre2 << " bits\n";

    Density rho = Density::pure(psi);
    rho.depolarize(0, 0.2);                     // 20% depolarizing noise
    std::cout << "log2 RoM = " << std::log2(robustness(rho)) << '\n'
              << "W2       = " << moments(rho).witness2 << " bits\n";
}
