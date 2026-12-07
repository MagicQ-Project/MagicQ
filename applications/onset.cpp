// Xiao & Ryu, arXiv:2606.13606v1, Fig. 1(e). Infinite Haar-product ensemble.
#include <iomanip>
#include <iostream>
#include <magicq/models.hpp>
int main() {
    auto density = magicq::annealed_brickwork_onset();
    std::cout << "sublayers,periods,annealed_bits_per_site\n" << std::setprecision(15);
    for (unsigned k = 0; k < density.size(); ++k)
        std::cout << k << ',' << k / 2. << ',' << density[k] << '\n';
}
