#include <cmath>
#include <magicq/magicq.hpp>
#include <stdexcept>
using namespace magicq;
int main() {
    const auto ref = tebd_xxz(MPS::product("010101"), .125, 4, 1., 1., {64, 1e-24}).state.state();
    const auto charge = tebd_u1("010101", .125, 4, 1., 1., {64, 1e-24});
    auto y = charge.state.state();
    if (charge.max_sectors < 2 || charge.largest_bond <= charge.largest_sector)
        throw std::runtime_error("missing charge sectors");
    for (size_t i = 0; i < 64; i++)
        if (!(std::abs(ref.amplitudes()[i] - y.amplitudes()[i]) < 1e-10))
            throw std::runtime_error("different XXZ evolutions");
    auto b = IPEPS::ising(0., .3).ctmrg();
    if (!b.converged || !(std::abs(b.z - std::tanh(.3)) < 1e-12))
        throw std::runtime_error("incorrect product magnetization");
    auto g = PEPS::product(2, 2, "0110");
    auto f = tebd_2d(g, .1, 1, 16);
    auto rev = tebd_2d(f.state, -.1, 1, 32);
    if (!(std::abs(rev.state.amplitude("0110") - Complex(1.)) < 1e-9))
        throw std::runtime_error("time reversal failed");
}
