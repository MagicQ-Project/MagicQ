// Trace one paired XOR block of the Pauli transform. See Huang et al.,
// Phys. Rev. Research 8, L042005 (2026), doi:10.1103/f7ss-6tl1.
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <magicq/magicq.hpp>
#include <stdexcept>

int main() {
    using namespace magicq;
    State psi = State::zero(2);
    Circuit(2).h(0).t(0).cnot(0, 1).apply(psi);
    const auto &amplitude = psi.amplitudes();
    // Mask 11 flips both bits. Clearing bit 0 leaves representatives 00 and 10.
    const Complex u = amplitude[0] * std::conj(amplitude[3]);
    const Complex v = amplitude[2] * std::conj(amplitude[1]);
    std::cout << std::fixed << std::setprecision(6);
    std::cout << "D[00] = " << u << "\nD[10] = " << v << "\nFWHT half = " << u + v << "  " << u - v
              << '\n';
    pauli_blocks(psi, [&](std::size_t x, const std::vector<double> &row) {
        if (x != 3)
            return;
        std::cout << "z = 00 01 10 11\nsigned:";
        for (double value : row)
            std::cout << ' ' << value;
        std::cout << '\n';
        const double r = std::sqrt(.5);
        const std::array<double, 4> expected{r, r, r, -r};
        for (std::size_t z = 0; z < row.size(); ++z)
            if (std::abs(row[z] - expected[z]) > 1e-12)
                throw std::runtime_error("signed two-qubit Pauli row failed");
    });
    auto result = moments(psi);
    std::cout << "F = " << result.fourth_moment << "\nM2 = " << result.sre2 << " bits\n";
    return std::abs(result.fourth_moment - .75) > 1e-12;
}
