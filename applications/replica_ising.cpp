// Appendix C, Fig. 4 of Tobias Haug and Lorenzo Piroli, Phys. Rev. B 107, 035148
// (2023), doi:10.1103/PhysRevB.107.035148. Compare fresh DMRG states with an
// independent residual-controlled even-sector diagonalization of their open Ising chain.
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <magicq/magicq.hpp>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace magicq;
struct Reference {
    State psi;
    double energy, residual;
};

Reference exact_even_state(unsigned n, double h) {
    const std::size_t size = std::size_t(1) << n;
    std::vector<double> psi(size), diagonal(size), image(size);
    std::vector<std::size_t> even;
    for (std::size_t b = 0; b < size; ++b) {
        unsigned occupied = 0;
        for (auto bits = b; bits; bits &= bits - 1)
            ++occupied;
        diagonal[b] = -h * (double(n) - 2. * occupied);
        if (occupied % 2 == 0) {
            even.push_back(b);
            psi[b] = std::sqrt(2. / size);
        }
    }
    // The positive shift targets the lowest eigenvalue of H. Every update
    // stays in the even sector because X_j X_(j+1) flips two neighboring bits.
    const double shift = n * h + n;
    for (unsigned iteration = 0; iteration < 6000; ++iteration) {
        double energy = 0;
        for (auto b : even) {
            double v = diagonal[b] * psi[b];
            for (unsigned j = 0; j + 1 < n; ++j)
                v -= psi[b ^ (std::size_t(3) << j)];
            image[b] = v;
            energy += v * psi[b];
        }
        double residual2 = 0, norm2 = 0;
        for (auto b : even) {
            double r = image[b] - energy * psi[b];
            residual2 += r * r;
            image[b] = shift * psi[b] - image[b];
            norm2 += image[b] * image[b];
        }
        if (std::sqrt(residual2) < 2e-11)
            return {State(Amplitudes(psi.begin(), psi.end())), energy, std::sqrt(residual2)};
        const double scale = 1. / std::sqrt(norm2);
        for (auto b : even)
            psi[b] = image[b] * scale;
    }
    throw std::runtime_error("even-sector diagonalization failed its residual tolerance");
}

// The squared norm orthogonal to a normalized reference is 1-fidelity.
// It remains meaningful when subtracting the squared overlap from one loses digits.
double infidelity(const State &x, const State &reference) {
    const auto &a = x.amplitudes(), &b = reference.amplitudes();
    Complex projection{};
    double ref_norm = 0, norm = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        projection += std::conj(b[i]) * a[i];
        norm += std::norm(a[i]);
        ref_norm += std::norm(b[i]);
    }
    projection /= ref_norm;
    double orthogonal_norm = 0;
    for (std::size_t i = 0; i < a.size(); ++i)
        orthogonal_norm += std::norm(a[i] - projection * b[i]);
    return orthogonal_norm / norm;
}
} // namespace

int main(int argc, char **argv) try {
    using namespace magicq;
    if (argc != 3)
        throw std::invalid_argument("usage: magicq_replica_ising sites h_over_J");
    const unsigned n = std::stoul(argv[1]);
    const double h = std::stod(argv[2]);
    if (n < 4 || n > 14 || !std::isfinite(h) || h <= 0)
        throw std::invalid_argument("use 4..14 sites and h>0");
    auto ed = exact_even_state(n, h);
    const double to_density = std::log(2.) / n;
    const double m_ed = moments(ed.psi).sre2 * to_density;
    const auto physical = OperatorMPO::ising(n, h);
    const auto sector = OperatorMPO::ising(n, h, 1., false, .5);
    const auto parity = OperatorMPO::pauli_sum({{1., std::string(n, 'Z')}});
    Circuit cat(n);
    cat.h(0);
    for (unsigned i = 1; i < n; ++i)
        cat.cnot(i - 1, i);
    for (unsigned i = 0; i < n; ++i)
        cat.h(i);
    auto initial = MPS::product(std::string(n, '0'));
    initial.apply(cat, {2, 1e-14});
    std::cout
        << "n,h,cap,bond,cutoff,energy,ed_energy,ed_residual,dmrg_residual,sweeps,discarded,parity,"
           "infidelity,m_ed_nats,m_dense_nats,m_replica_nats,abs_error_nats\n"
        << std::setprecision(16);
    for (unsigned cap : {2u, 3u, 4u, 6u, 8u}) {
        DmrgOptions opts;
        opts.sweeps = 12;
        opts.krylov_dimension = 24;
        opts.tolerance = 1.e-11;
        opts.truncation = {cap, 1.e-15};
        opts.initial_jitter = 0;
        auto gs = dmrg(sector, initial, opts);
        auto state = gs.state.state();
        double m = moments(state).sre2 * to_density;
        std::size_t bond = 0;
        for (const auto &t : gs.state.tensors())
            bond = std::max(bond, t.right);
        double replica = std::numeric_limits<double>::quiet_NaN();
        // The explicit MPO moment scales as bond^8. On expensive rows evaluate
        // the same pure-MPS observable exactly with the dense Pauli transform.
        if (bond <= 4 || (bond <= 6 && std::abs(h - 1.) < 1e-12)) {
            replica = MPO::pure(gs.state).replica_moments().sre2 * to_density;
            if (std::abs(replica - m) > 2e-10)
                throw std::runtime_error("replica / XOR mismatch");
        }
        std::cout << n << ',' << h << ',' << cap << ',' << bond << ',' << opts.truncation.cutoff << ','
                  << physical.expectation(gs.state).real() << ',' << ed.energy << ',' << ed.residual
                  << ',' << gs.max_local_residual << ',' << gs.sweep_energies.size() << ','
                  << gs.last_discarded_weight_sum << ',' << parity.expectation(gs.state).real() << ','
                  << infidelity(state, ed.psi) << ',' << m_ed << ',' << m << ',' << replica << ','
                  << std::abs(m - m_ed) << '\n';
    }
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
