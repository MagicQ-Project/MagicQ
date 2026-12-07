#include <iomanip>
#include <iostream>
#include <magicq/magicq.hpp>

int main() {
    using namespace magicq;
    auto rho = PauliDensity::zero(1);
    Circuit(1).h(0).t(0).apply(rho);
    rho.depolarize(0, 0.2);

    // Haug and Tarabunga, doi:10.1038/s41534-026-01189-z, Appendix C.
    std::cout << std::fixed << std::setprecision(6);
    for (auto point : mixed_witnesses(rho, {0.5, 1., 2., 3.})) {
        std::cout << point.order << "  " << point.witness << "  " << point.filtered_witness.value()
                  << " bits\n";
    }
    rho.depolarize(0, 1.);
    auto mixed = mixed_witnesses(rho, {3.}).front();
    if (!mixed.filtered_witness)
        std::cout << "The maximally mixed state has no nonidentity Pauli weight.\n";
}
