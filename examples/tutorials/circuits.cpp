#include <algorithm>
#include <complex>
#include <iostream>
#include <magicq/magicq.hpp>

int main() {
    using namespace magicq;
    State bell = State::zero(2);
    Circuit(2).h(0).cnot(0, 1).apply(bell);
    std::cout << "amplitudes:";
    for (std::size_t k = 0; k < 4; ++k)
        std::cout << ' ' << bell.amplitudes()[k].real();
    std::cout << "\nZZ=" << pauli_expectation(bell, 0, 3)
              << "  XX=" << pauli_expectation(bell, 3, 0)
              << "  YY=" << pauli_expectation(bell, 3, 3) << '\n';

    unsigned counts[4] = {};
    for (std::size_t outcome : bell.sample_basis(1000, 7))
        ++counts[outcome];
    std::cout << "shots 00, 01, 10, 11: " << counts[0] << ' ' << counts[1]
              << ' ' << counts[2] << ' ' << counts[3] << '\n';

    // The same CNOT typed in by hand. Sites are {control, target}; the
    // first listed site is the low bit of the row-major 4 x 4 matrix.
    Gate by_hand({0, 1}, {1, 0, 0, 0,
                          0, 0, 0, 1,
                          0, 0, 1, 0,
                          0, 1, 0, 0});
    State again = State::zero(2);
    Circuit(2).h(0).add(by_hand).apply(again);
    double gap = 0;
    for (std::size_t k = 0; k < 4; ++k)
        gap = std::max(gap, std::abs(again.amplitudes()[k] -
                                     bell.amplitudes()[k]));
    std::cout << "hand-written CNOT differs by " << gap << '\n';
}
