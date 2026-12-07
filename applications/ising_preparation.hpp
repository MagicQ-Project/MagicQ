#pragma once

// Ground-state preparation shared by the sampled Ising laboratory and its dense check.
// Lami and Collura, doi:10.1103/PhysRevLett.131.180401, Fig. 4.
// Even-sector spectrum: Pfeuty, doi:10.1016/0003-4916(70)90270-8.
#include <cmath>
#include <limits>
#include <magicq/magicq.hpp>
#include <stdexcept>

namespace magicq_paper {
using magicq::Circuit;
using magicq::DmrgOptions;
using magicq::MPS;
using magicq::OperatorMPO;
using magicq::Truncation;
struct Preparation {
    MPS psi;
    double discarded = 0;
    double energy = std::numeric_limits<double>::quiet_NaN();
    double exact_energy = std::numeric_limits<double>::quiet_NaN();
    double parity = std::numeric_limits<double>::quiet_NaN();
    unsigned sweeps = 0;
    double residual = std::numeric_limits<double>::quiet_NaN();
    bool converged = false;
};

inline Preparation ground_chain(unsigned n, double h, Truncation trunc, std::uint64_t seed) {
    auto seed_state = MPS::product(std::string(n, '0'));
    if (h < 1) {
        // The symmetric Ising cat is even under product Z. Stay in that sector in the ordered phase.
        Circuit cat(n);
        cat.h(0);
        for (unsigned q = 1; q < n; ++q)
            cat.cnot(q - 1, q);
        for (unsigned q = 0; q < n; ++q)
            cat.h(q);
        seed_state.apply(cat, {2, 1e-14});
    }
    // The commuting bias lifts the even/odd near-degeneracy. Measure H without
    // the bias below, and explicitly verify parity before reporting magic.
    auto sector_hamiltonian = OperatorMPO::ising(n, h, 1., true, .5);
    DmrgOptions opt;
    opt.truncation = trunc;
    opt.sweeps = 8;
    opt.krylov_dimension = 24;
    opt.initial_jitter = 0;
    opt.tolerance = 2e-9;
    opt.seed = seed;
    auto ground = dmrg(sector_hamiltonian, seed_state, opt);
    Preparation p{std::move(ground.state)};
    p.energy = OperatorMPO::ising(n, h, 1., true).expectation(p.psi).real();
    p.exact_energy = 0;
    for (unsigned j = 0; j < n; ++j) {
        double k = std::acos(-1.) * (2 * j + 1) / n;
        p.exact_energy -= std::hypot(h - std::cos(k), std::sin(k));
    }
    p.parity = OperatorMPO::pauli_sum({{1., std::string(n, 'Z')}}).expectation(p.psi).real();
    if (std::abs(p.parity - 1.) > 1e-6)
        throw std::runtime_error(
            "even parity not reached; check cap, cutoff and ground-state residual");
    p.discarded = ground.last_discarded_weight_sum;
    p.sweeps = static_cast<unsigned>(ground.sweep_energies.size());
    p.residual = ground.max_local_residual;
    p.converged = ground.sweep_converged;
    return p;
}
} // namespace magicq_paper
