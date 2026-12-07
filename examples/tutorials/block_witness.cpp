// Subsystem witness W2: Haug and Tarabunga, doi:10.1038/s41534-026-01189-z.
// Bits here. The many-body reference study uses natural logarithms.
#include <cmath>
#include <iomanip>
#include <iostream>
#include <magicq/magicq.hpp>
#include <stdexcept>

int main() {
    using namespace magicq;
    MPS psi = MPS::product("000");
    Circuit prepare(3);
    prepare.h(0).t(0).h(1).cnot(1, 2);
    psi.apply(prepare, {0, 0});
    const auto prefixes = MPO::pure(psi).prefix_moments();
    auto block = psi.reduced({0, 1}); // T state times a maximally mixed qubit
    const double rom = robustness(block);
    std::cout << std::fixed << std::setprecision(6);
    for (unsigned j = 0; j < prefixes.size(); ++j)
        std::cout << "length " << j + 1 << ": purity " << prefixes[j].purity << ", W2 "
                  << prefixes[j].witness2 << " bits\n";
    std::cout << "two-qubit robustness " << rom << '\n';
    const double t = std::log2(4. / 3.);
    if (std::abs(prefixes[1].witness2 - (t - 2)) > 1e-11 || std::abs(rom - std::sqrt(2.)) > 1e-9)
        throw std::runtime_error("subsystem example disagrees with the product-state checks");
}
