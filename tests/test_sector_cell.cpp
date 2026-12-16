#include <magicq/magicq.hpp>
#include <stdexcept>
using namespace magicq;

int main() {
    auto ground = dmrg_u1("01010101");
    if (!(std::abs(ground.sweep_energies.back() + 3.37493259868789) < 1e-9))
        throw std::runtime_error("sector ground energy");
    auto actual = tdvp_u1("01", .05, 4).state.state();
    auto expected = evolve_exact(MPS::product("01").state(), xxz_hamiltonian(2), .2);
    for (unsigned i = 0; i < 4; i++)
        if (!(std::abs(actual.amplitudes()[i] - expected.amplitudes()[i]) < 1e-10))
            throw std::runtime_error("sector dynamics");
    PepsTensor a{1, 1, 1, 1, 2, {1., Complex(0., 1.)}}, b{1, 1, 1, 1, 2, {0., 1.}};
    UnitCellIPEPS cell(1, 2, {a, b});
    auto m = cell.observe(0, 0);
    if (!m.converged || !(std::abs(m.y - 1.) < 1e-12))
        throw std::runtime_error("complex cell");
    auto u = full_update_cell(cell, 0, 1, .25);
    auto f = full_update(PEPS::product(2, 2, "0101"), 0, 1, .25);
    if (!(u.final_error <= u.initial_error + 1e-12 && f.final_error < 1e-7))
        throw std::runtime_error("full update");
}
