#include <iostream>
#include <magicq/magicq.hpp>
int main() {
    using namespace magicq;
    auto superposition = Density::pure(State::plus(1));
    auto mixture = Density::mixture({0.5, 0.5}, {State::zero(1), State::basis(1, 1)});
    for (const auto &rho : {superposition, mixture}) {
        std::cout << "P(0)=" << rho.probability(0) << " coherence=" << rho.elements()[1]
                  << " purity=" << rho.purity() << " X=" << pauli_expectation(rho, 1, 0) << '\n';
    }
    auto bell = State::zero(2);
    Circuit(2).h(0).cnot(0, 1).apply(bell);
    auto pair = Density::pure(bell);
    std::cout << "pair purity=" << pair.purity() << " left purity=" << pair.reduced({0}).purity()
              << " right purity=" << pair.reduced({1}).purity() << '\n';
}
