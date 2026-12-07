// Schmidt decomposition in mixed-canonical form: Schollwoeck, doi:10.1016/j.aop.2010.09.012.
// Pure-state stabilizer Renyi entropy: Leone et al., doi:10.1103/PhysRevLett.128.050402.
#include <algorithm>
#include <iomanip>
#include <iostream>
#include <magicq/magicq.hpp>

int main() {
    using namespace magicq;
    Circuit bell(2), t_product(2);
    bell.h(0).cnot(0, 1);
    t_product.h(0).t(0);
    auto measure = [](const Circuit &preparation) {
        auto pair = MPS::product("00");
        pair.apply(preparation, {0, 0});
        const double magic = MPO::pure(pair).replica_moments().sre2;
        // The pure-state quantity is nonnegative up to floating-point roundoff.
        std::cout << pair.entanglement_entropy(1) << " entanglement bits, "
                  << std::max(0., magic) << " magic bits\n";
    };
    std::cout << std::fixed << std::setprecision(6) << "Bell pair: ";
    measure(bell);
    std::cout << "Product T: ";
    measure(t_product);
    const auto mixed = Density::maximally_mixed(1);
    std::cout << "Mixed qubit: " << mixed.von_neumann_entropy() << " entropy bits\n";
}

