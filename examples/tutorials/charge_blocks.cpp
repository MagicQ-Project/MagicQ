// Ares, Murciano and Calabrese, doi:10.1038/s41467-023-37747-8.
// The eigenvalue of the subsystem number operator is the number of occupied sites.
#include <cmath>
#include <iomanip>
#include <iostream>
#include <magicq/magicq.hpp>

int main() {
    using namespace magicq;
    auto local = Density::pure(State::plus(1));
    auto product = MPO::product(std::vector<Density>(128, local));
    auto prefixes = product.prefix_charge_asymmetry();
    std::cout << std::setprecision(10);
    for (unsigned length : {1u, 2u, 16u, 64u, 128u}) {
        auto block = prefixes[length-1];
        // In a plus product state the dephased block has binomial charge weights.
        auto exact = 2*length*std::log(2.) + 2*std::lgamma(length+1.) - std::lgamma(2*length+1.);
        std::cout << length << " sites   " << block.asymmetry_nats
                  << " nats   exact " << exact << '\n';
    }
    auto bell = State::zero(2);
    Circuit(2).x(1).h(0).cnot(0,1).apply(bell);
    std::cout << "The one-particle Bell state gives "
              << charge_asymmetry(Density::pure(bell)).asymmetry_nats << " nats.\n";
}
