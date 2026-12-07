#include <iostream>
#include <magicq/magicq.hpp>
int main() {
    using namespace magicq;
    State t = State::plus(1);
    Circuit(1).t(0).apply(t);
    State bell = State::zero(2);
    Circuit(2).h(0).cnot(0, 1).apply(bell);
    for (const auto &psi : {State::zero(1), State::plus(1), bell, t}) {
        auto fast = moments(psi, 2);
        std::cout << "M2 exact=" << fast.sre2 << " enumeration=" << reference_moments(psi).sre2
                  << " weight sectors:";
        for (auto w : fast.weight_fourth)
            std::cout << ' ' << w;
        std::cout << '\n';
    }
    const auto orders = renyi_entropies(t, {1, 2, 3});
    std::cout << "T state M1,M2,M3: " << orders[0] << ' ' << orders[1] << ' ' << orders[2] << '\n';
}
