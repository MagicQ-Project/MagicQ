#include <cmath>
#include <iostream>
#include <magicq/magicq.hpp>
int main() {
    using namespace magicq;
    constexpr unsigned n = 6;
    const double dt = 0.1, delta = 1.2;
    auto psi = MPS::product("010101");
    auto initial = psi.state();
    auto h = xxz_hamiltonian(n, delta);
    auto step = xxz_step(n, dt, delta);
    std::cout << "time,exact_M2,MPS_statevector_M2,sampled_M2,stderr,sum_Z,largest_bond\n";
    for (unsigned t = 0; t <= 4; ++t) {
        auto dense = evolve_exact(initial, h, dt * t);
        auto est = psi.sample_sre2(120, 42 + t);
        unsigned bond = 1;
        double sum_z = 0;
        for (unsigned q = 0; q < n; ++q) {
            sum_z += pauli_expectation(psi.reduced({q}), 0, 1);
            bond = std::max(bond, static_cast<unsigned>(psi.tensors()[q].right));
        }
        std::cout << t * dt << ',' << moments(dense).sre2 << ',' << moments(psi.state()).sre2 << ','
                  << est.value << ',' << est.standard_error << ',' << sum_z << ',' << bond << '\n';
        if (t < 4)
            psi.apply(step, {16, 1e-13});
    }
}
