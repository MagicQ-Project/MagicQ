#include <cmath>
#include <iostream>
#include <magicq/magicq.hpp>
#include <stdexcept>

int main() {
    using namespace magicq;
    const auto initial = MPS::product("01");
    const auto h = OperatorMPO::xxz(2);
    const auto exact = evolve_exact(initial.state(), xxz_hamiltonian(2), 0.2);
    for (const auto &run : {tebd_xxz(initial, 0.05, 4), tdvp(h, initial, 0.05, 4)}) {
        auto actual = run.state.state();
        if (run.times.size() != 5 || run.energies.size() != 5)
            throw std::runtime_error("invalid time series");
        for (unsigned i = 0; i < 4; ++i)
            if (!(std::abs(actual.amplitudes()[i] - exact.amplitudes()[i]) < 1e-11))
                throw std::runtime_error("two-site XXZ mismatch");
    }
    auto p = PEPS::product(2, 3, "010101");
    if (p.amplitude("010101") != Complex(1) ||
        std::abs(p.boundary_pauli("IZIIII", 2).value + 1.) > 1e-12 ||
        std::abs(p.pauli_expectation("IZIIII") + 1.) > 1e-12)
        throw std::runtime_error("PEPS site order or normalization");
}
