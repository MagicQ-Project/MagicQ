#include <cmath>
#include <iostream>
#include <magicq/magicq.hpp>

int main() {
    using namespace magicq;
    const double a = std::sqrt(0.5);
    State plus({a, a}), minus({a, -a});
    for (const State &psi : {plus, minus})
        std::cout << "P(0)=" << psi.probability(0)
                  << "  P(1)=" << psi.probability(1)
                  << "  <X>=" << pauli_expectation(psi, 1, 0) << '\n';

    State three = State::basis(3, 5);           // index 5 = binary 101
    std::cout << "index 5: <Z> on q0, q1, q2 = "
              << pauli_expectation(three, 0, 1) << ' '
              << pauli_expectation(three, 0, 2) << ' '
              << pauli_expectation(three, 0, 4) << '\n';

    unsigned ones = 0;
    for (std::size_t outcome : plus.sample_basis(1000, 7))
        ones += outcome;
    std::cout << "1000 shots on |+>: " << ones << " ones\n";
}
