#include <cmath>
#include <iostream>
#include <magicq/magicq.hpp>
int main() {
    using namespace magicq;
    const double a = std::sqrt(0.5);
    State plus({a, a}), minus({a, -a});
    for (const auto &state : {plus, minus}) {
        std::cout << "P(0)=" << state.probability(0) << " P(1)=" << state.probability(1)
                  << " X=" << pauli_expectation(state, 1, 0) << '\n';
    }
    std::cout << "q0 set, P(001)=" << State::basis(3, 1).probability(1) << '\n';
    std::cout << "q2 set, P(100)=" << State::basis(3, 4).probability(4) << '\n';
}
