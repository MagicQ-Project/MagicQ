// Real-time evolution of matrix-product states.
//  * TEBD: Vidal, doi:10.1103/PhysRevLett.93.040502, with the second-order XXZ step xxz_step.
//  * Two-site TDVP, projector-splitting integrator: Haegeman, Lubich, Oseledets, Vandereycken
//    and Verstraete, doi:10.1103/PhysRevB.94.165116; Lubich, Oseledets and Vandereycken,
//    doi:10.1137/140976546. Local exponentials by Lanczos, Hochbruck and Lubich,
//    doi:10.1137/S0036142995280572.
#include "local_solvers.hpp"
#include <Eigen/Eigenvalues>

namespace magicq {
using namespace detail;
using namespace detail::sweep;
namespace {
void check_truncation(const Truncation &t) {
    require(std::isfinite(t.cutoff) && t.cutoff >= 0 && t.cutoff < 1, "cutoff must be in [0,1)");
}
std::size_t largest_bond(const Chain &c) {
    std::size_t bond = 1;
    for (const auto &a : c)
        bond = std::max(bond, a.right);
    return bond;
}
double evolve_pair(Chain &c, std::size_t i, const OperatorMPO &op, const Env &left, const Env &right,
                   double tau, bool center_right, const TdvpOptions &opt) {
    const auto l = c[i].left, r = c[i + 1].right;
    Effective h(left, right, op.tensors()[i], op.tensors()[i + 1]);
    auto theta = propagate(h, pair_vector(c, i), tau, opt);
    return split_pair(c, i, pair_matrix(theta, l, r), opt.truncation, center_right, true);
}
void evolve_site(Chain &c, std::size_t i, const OperatorMPO &op, const Env &left, const Env &right,
                 double tau, const TdvpOptions &opt) {
    auto h = Effective::one_site(left, right, op.tensors()[i]);
    const auto l = c[i].left, r = c[i].right;
    c[i] = vector_site(propagate(h, site_vector(c[i]), tau, opt), l, r);
}
double real_energy(const Complex &e) {
    require(std::isfinite(e.real()) && std::abs(e.imag()) <= 1e-8 * (1 + std::abs(e.real())),
            "non-real energy: the operator MPO is not Hermitian");
    return e.real();
}
} // namespace

TimeEvolution tebd_xxz(const MPS &initial, double dt, unsigned steps, double delta, double exchange,
                       Truncation truncation) {
    require(std::isfinite(dt * steps) && steps > 0,
            "TEBD needs a finite time step and at least one step");
    check_truncation(truncation);
    const auto n = initial.qubits();
    const auto step = xxz_step(n, dt, delta, exchange); // validates delta and exchange
    const auto h = OperatorMPO::xxz(n, delta, exchange);
    TimeEvolution out{initial, {0.}, {real_energy(h.expectation(initial))}, 0., 1};
    out.largest_bond = largest_bond(initial.tensors());
    for (unsigned k = 0; k < steps; ++k) {
        const auto info = out.state.apply(step, truncation);
        out.discarded_weight_sum += info.discarded_weight_sum;
        out.largest_bond = std::max(out.largest_bond, info.largest_bond);
        out.times.push_back((k + 1) * dt);
        out.energies.push_back(real_energy(h.expectation(out.state)));
    }
    return out;
}

TimeEvolution tdvp(const OperatorMPO &op, const MPS &initial, double dt, unsigned steps,
                   TdvpOptions options) {
    const std::size_t n = initial.qubits();
    require(op.qubits() == n && n >= 2, "two-site TDVP needs matching chains of at least two sites");
    require(std::isfinite(dt * steps) && steps > 0,
            "TDVP needs a finite time step and at least one step");
    require(options.krylov_dimension >= 2 && std::isfinite(options.tolerance) && options.tolerance > 0,
            "invalid TDVP Krylov options");
    check_truncation(options.truncation);
    const auto &w = op.tensors();
    auto c = initial.tensors();
    right_canonical(c); // orthogonality center on site 0
    std::vector<Env> left(n + 1), right(n + 1);
    left[0] = boundary();
    right[n] = boundary();
    for (std::size_t i = n; i > 0; --i)
        right[i - 1] = advance(right[i], c[i - 1], w[i - 1], false);
    auto energy = [&] { return real_energy(advance(right[1], c[0], w[0], false).front()(0, 0)); };
    std::vector<double> times{0.}, energies{energy()};
    double discarded = 0;
    std::size_t bond = largest_bond(c);
    const double half = dt / 2;
    for (unsigned k = 0; k < steps; ++k) {
        // Left to right: pair forward, then the new center backward, by dt/2.
        for (std::size_t i = 0; i + 1 < n; ++i) {
            discarded += evolve_pair(c, i, op, left[i], right[i + 2], half, true, options);
            left[i + 1] = advance(left[i], c[i], w[i], true);
            if (i + 2 < n)
                evolve_site(c, i + 1, op, left[i + 1], right[i + 2], -half, options);
        }
        // Right to left, the mirror image; the last pair of the first sweep and the first
        // pair of this sweep together advance that bond by dt.
        for (std::size_t i = n - 1; i-- > 0;) {
            discarded += evolve_pair(c, i, op, left[i], right[i + 2], half, false, options);
            right[i + 1] = advance(right[i + 2], c[i + 1], w[i + 1], false);
            if (i > 0)
                evolve_site(c, i, op, left[i], right[i + 1], -half, options);
        }
        bond = std::max(bond, largest_bond(c));
        times.push_back((k + 1) * dt);
        energies.push_back(energy());
    }
    return {MPS(std::move(c)), std::move(times), std::move(energies), discarded, bond};
}
} // namespace magicq
