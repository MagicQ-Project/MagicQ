// Charge diffusion motivated by Xiao & Ryu, arXiv:2606.13606v1.
// This program computes the moment of the averaged profile.
#include <iomanip>
#include <iostream>
#include <magicq/models.hpp>
int main() {
    std::cout << "periods,variance,fourth,gaussian_fourth,mass\n" << std::setprecision(15);
    for (auto point : magicq::diffusive_charge_kernel(4096, 1024))
        std::cout << point.periods << ',' << point.variance << ',' << point.fourth << ','
                  << 3 * point.variance * point.variance << ',' << point.mass << '\n';
}
