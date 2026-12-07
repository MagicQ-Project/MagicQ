#include <iomanip>
#include <iostream>
#include <magicq/magicq.hpp>
int main() {
    using namespace magicq;
    auto h = OperatorMPO::xxz(8);
    auto ground = dmrg(h, MPS::product("01010101"), {4, 32, 1e-9, {16, 1e-12}});
    for (std::size_t k = 0; k < ground.sweep_energies.size(); ++k)
        std::cout << "sweep " << k + 1 << " energy " << std::setprecision(10)
                  << ground.sweep_energies[k] << '\n';
    auto m = ground.state.sample_sre2(300, 12);
    std::cout << "local residual " << ground.max_local_residual << " discarded "
              << ground.last_discarded_weight_sum << " M2 " << m.value << " +/- " << m.standard_error
              << " bits\n";
}
