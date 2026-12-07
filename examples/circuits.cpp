#include <iostream>
#include <magicq/magicq.hpp>
int main() {
    using namespace magicq;
    auto psi = State::zero(2);
    Circuit(2).h(0).cnot(0, 1).apply(psi);
    for (std::size_t i = 0; i < 4; ++i) {
        std::cout << "index " << i << " amplitude " << psi.amplitudes()[i] << '\n';
    }
    std::cout << "ZZ=" << pauli_expectation(psi, 0, 3) << " XX=" << pauli_expectation(psi, 3, 0)
              << " YY=" << pauli_expectation(psi, 3, 3) << '\n';
    unsigned counts[4] = {};
    for (auto outcome : psi.sample_basis(1000, 7))
        ++counts[outcome];
    std::cout << "shots [00,01,10,11] " << counts[0] << ' ' << counts[1] << ' ' << counts[2] << ' '
              << counts[3] << '\n';
}
