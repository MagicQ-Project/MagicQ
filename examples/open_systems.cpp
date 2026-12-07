#include <iostream>
#include <magicq/magicq.hpp>
int main() {
    using namespace magicq;
    for (double p : {0.0, 0.1, 0.5, 1.0}) {
        const auto input = Density::pure(State::plus(1));
        auto noisy = input;
        noisy.depolarize(0, p);
        auto dephased = input;
        dephased.dephase(0, p);
        std::cout << "p=" << p << " trace=" << noisy.probability(0) + noisy.probability(1)
                  << " purity=" << noisy.purity() << " X=" << pauli_expectation(noisy, 1, 0)
                  << " dephased P(0)=" << dephased.probability(0)
                  << " dephased coherence=" << dephased.elements()[1].real() << '\n';
    }
    auto excited = Density::pure(State::basis(1, 1));
    excited.amplitude_damp(0, 0.25);
    std::cout << "excited population after damping=" << excited.probability(1) << '\n';
    auto thermal = gibbs(1, {1, 0, 0, -1}, 1.0);
    std::cout << "thermal Z at beta=1: " << pauli_expectation(thermal, 0, 1) << '\n';
}
