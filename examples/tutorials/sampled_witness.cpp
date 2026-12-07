// Mixed-state witness of Haug and Tarabunga (doi:10.1038/s41534-026-01189-z).
// Conditional Born draws in a Pauli MPS follow Ferris and Vidal
// (doi:10.1103/PhysRevB.85.165146) and Tarabunga et al. (doi:10.1103/PhysRevLett.133.010601).
#include <cmath>
#include <iomanip>
#include <iostream>
#include <magicq/magicq.hpp>
#include <stdexcept>

int main() {
    using namespace magicq;
    auto local = State::plus(1);
    Circuit(1).t(0).apply(local);
    auto noisy = Density::pure(local);
    noisy.depolarize(0, .04);
    auto rho = MPO::product(std::vector<Density>(32, noisy));
    // Rotate only within the measured subsystem. Its mixedness and magic are unchanged by CNOT.
    Circuit encode(32);
    encode.cnot(0, 1).cnot(1, 2).cnot(2, 3);
    rho.apply(encode, {0, 1e-14});
    const auto x = rho.sample_witness2(16384, 18409, 4);
    const double exact = 4. * moments(noisy).witness2;
    std::cout << std::fixed << std::setprecision(6)
              << "four-site purity " << std::exp2(x.log2_purity) << '\n'
              << "sampled W2 " << x.witness_bits << " bits\n"
              << "95% interval [" << x.lower_95_bits << ", " << x.upper_95_bits << "] bits\n"
              << "exact W2 " << exact << " bits\n";
    if (x.lower_95_bits > exact || x.upper_95_bits < exact)
        throw std::runtime_error("reference lies outside this fixed-seed example interval");
}
