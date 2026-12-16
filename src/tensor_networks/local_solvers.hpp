#pragma once
#include "sweep.hpp"
#include <random>
namespace magicq::detail::sweep {
struct Ritz {
    Vec vector;
    double residual;
};
template <class Op> Ritz lowest(const Op &h, Vec v, const DmrgOptions &opt, std::mt19937_64 &rng) {
    // A reproducible small component in the solver basis lets a product seed leave its initial sector.
    const double jitter = opt.initial_jitter / std::sqrt(double(v.size()));
    for (Eigen::Index i = 0; i < v.size(); ++i) {
        double a = double(rng() >> 11) * 0x1.0p-52 - 1, b = double(rng() >> 11) * 0x1.0p-52 - 1;
        v(i) += jitter * Complex(a, b);
    }
    v.normalize();
    const auto kmax = std::min<Eigen::Index>(opt.krylov_dimension, v.size());
    double residual = 0;
    for (unsigned restart = 0; restart < opt.local_restarts; ++restart) {
        auto k = lanczos(h, v, kmax, "DMRG requires a Hermitian Hamiltonian", opt.tolerance);
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solve(k.tri.topLeftCorner(k.used, k.used));
        if (solve.info() != Eigen::Success)
            throw std::runtime_error("DMRG local Ritz solver failed");
        v = k.basis.leftCols(k.used) * solve.eigenvectors().col(0);
        v.normalize();
        double energy = solve.eigenvalues()(0);
        residual = (h(v) - energy * v).norm();
        if (residual <= opt.tolerance * (1 + std::abs(energy)))
            break;
    }
    return {std::move(v), residual};
}
// exp(-i tau H) v by Lanczos. The step is halved until the a-posteriori error estimate
// beta_m |e_m^T exp(-i tau T) e_1| of a unit vector is below the tolerance.
template <class Op> Vec propagate(const Op &h, const Vec &v, double tau, const TdvpOptions &opt) {
    const double norm = v.norm();
    require(norm > 0 && std::isfinite(norm), "zero or non-finite TDVP wave function");
    Vec x = v / norm;
    const auto kmax = std::min<Eigen::Index>(opt.krylov_dimension, x.size());
    double remaining = tau, step = tau;
    unsigned halvings = 0, attempts = 0;
    while (remaining != 0) {
        if (++attempts > 4096 || step == 0)
            throw std::runtime_error(
                "TDVP substep budget exceeded; increase krylov_dimension or decrease dt");

        auto k = lanczos(h, x, kmax, "TDVP requires a Hermitian Hamiltonian");
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solve(k.tri.topLeftCorner(k.used, k.used));
        if (solve.info() != Eigen::Success)
            throw std::runtime_error("TDVP Krylov eigensolver failed");
        const Eigen::MatrixXd &vectors = solve.eigenvectors();
        // Reuse the projected eigensystem when retrying a shorter substep.
        for (;;) {
            const double s = std::abs(step) >= std::abs(remaining) ? remaining : step;
            Vec phases(k.used);
            for (Eigen::Index j = 0; j < k.used; ++j)
                phases(j) = vectors(0, j) * std::exp(Complex(0, -s * solve.eigenvalues()(j)));
            Vec coefficients = vectors.cast<Complex>() * phases;
            const bool exact = k.invariant || k.used == x.size();
            const double error = exact ? 0 : k.next_beta * std::abs(coefficients(k.used - 1));
            if (!(error <= opt.tolerance)) {
                if (++halvings > 40)
                    throw std::runtime_error("TDVP Krylov exponential did not converge; increase "
                                             "krylov_dimension or decrease dt");
                step = s / 2;
                if (step == 0)
                    throw std::runtime_error("TDVP substep underflow");
                continue;
            }
            x = k.basis.leftCols(k.used) * coefficients;
            remaining = s == remaining ? 0 : remaining - s;
            break;
        }
    }
    return norm * x;
}
} // namespace magicq::detail::sweep
