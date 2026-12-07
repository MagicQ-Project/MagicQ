#include <cmath>
#include <iostream>
#include <magicq/magicq.hpp>

int main() {
    using namespace magicq;
    const double omega = 1.0, t = std::acos(-1.0) / 4;
    const Amplitudes h = {omega / 2, 0, 0, -omega / 2}; // (omega/2) Z, row-major
    State psi = evolve_exact(State::plus(1), h, t);
    std::cout << "<X> = " << pauli_expectation(psi, 1, 0) << '\n'
              << "M2 = " << moments(psi).sre2 << " bits\n";
}
