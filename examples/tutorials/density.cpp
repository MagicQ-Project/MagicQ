#include <iostream>
#include <magicq/magicq.hpp>

int main() {
    using namespace magicq;
    Density coherent = Density::pure(State::plus(1));
    Density blend = Density::mixture(
        {0.5, 0.5}, {State::zero(1), State::basis(1, 1)});
    for (const Density &rho : {coherent, blend})
        std::cout << "P(0)=" << rho.probability(0)
                  << "  rho01=" << rho.elements()[1].real()
                  << "  purity=" << rho.purity()
                  << "  <X>=" << pauli_expectation(rho, 1, 0) << '\n';

    State bell = State::zero(2);
    Circuit(2).h(0).cnot(0, 1).apply(bell);
    Density pair = Density::pure(bell);
    Density half = pair.reduced({0});           // trace out qubit 1
    std::cout << "pair purity=" << pair.purity()
              << "  half purity=" << half.purity()
              << "  half <Z>=" << pauli_expectation(half, 0, 1) << '\n';
}
