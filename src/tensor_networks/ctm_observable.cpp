#include "core/detail.hpp"
#include "ctm.hpp"
#include <Eigen/Eigenvalues>
#include <algorithm>
namespace magicq {
namespace {
using Matrix = Eigen::MatrixXcd;

// Split the ring across opposite corners. The trace contraction is bilinear:
// the bra conjugation has already been applied in the double layer.
Matrix half_ring(const detail::CtmSite &site, unsigned a, bool reverse) {
    const auto &e = site.edges[a], &f = site.edges[a + 1];
    const auto &c = site.corners[a], &d = site.corners[a + 1];
    Matrix out(c.rows() * f.front().cols(), e.size() * f.size());
    Matrix x, y;
    for (size_t i = 0; i < e.size(); ++i) {
        x.noalias() = c * e[i] * d;
        for (size_t j = 0; j < f.size(); ++j) {
            if (reverse)
                y.noalias() = (x * f[j]).transpose();
            else
                y.noalias() = x * f[j];
            out.col(i * f.size() + j) = Eigen::Map<Eigen::VectorXcd>(y.data(), y.size());
        }
    }
    return out;
}

template <int D> Eigen::Matrix<Complex, D, D> density(const PepsTensor &t, const detail::CtmSite &s) {
    const Matrix top = half_ring(s, 0, false), bottom = half_ring(s, 2, true);
    Matrix metric = top.transpose() * bottom;
    using Rho = Eigen::Matrix<Complex, D, D>;
    Rho rho = Rho::Zero(t.physical, t.physical);
    const size_t n = t.data.size() / t.physical;
    Eigen::Map<const Eigen::Matrix<Complex, D, Eigen::Dynamic>> a(t.data.data(), t.physical, n);
    for (size_t k = 0; k < n; ++k) {
        size_t r = k % t.right, d = k / t.right % t.down, l = k / t.right / t.down % t.left,
               u = k / t.right / t.down / t.left;
        Eigen::Matrix<Complex, 1, D> row(t.physical);
        row.setZero();
        for (size_t b = 0; b < n; ++b) {
            size_t R = b % t.right, down = b / t.right % t.down, L = b / t.right / t.down % t.left,
                   U = b / t.right / t.down / t.left;
            row += metric((u * t.up + U) * t.right * t.right + r * t.right + R,
                          (d * t.down + down) * t.left * t.left + l * t.left + L) *
                   a.col(b).adjoint();
        }
        rho.noalias() += a.col(k) * row;
    }
    Complex norm = rho.trace();
    detail::require(std::abs(norm) > 0 && std::isfinite(std::abs(norm)), "invalid CTM normalization");
    rho /= norm;
    detail::require(rho.allFinite(), "nonfinite CTM density");
    return rho;
}
CtmObservable local(const PepsTensor &t, const detail::CtmSite &s, const detail::CtmEnv &env) {
    const auto rho = density<2>(t, s);
    CtmObservable result;
    result.x = (rho(1, 0) + rho(0, 1)).real();
    result.y = (rho(1, 0) - rho(0, 1)).imag();
    result.z = (rho(0, 0) - rho(1, 1)).real();
    result.hermiticity_error = (rho - rho.adjoint()).norm();
    result.iterations = env.iterations;
    result.residual = env.residual;
    result.converged = env.converged && result.hermiticity_error < 1e-7 &&
                       std::hypot(result.x, result.y, result.z) <= 1 + 1e-8;
    for (auto &c : s.corners)
        result.largest_bond = std::max(result.largest_bond, size_t(std::max(c.cols(), c.rows())));
    return result;
}
} // namespace
CtmObservable UnitCellIPEPS::ctmrg(unsigned row, unsigned col, unsigned chi, unsigned iterations,
                                   double tolerance) const {
    detail::require(row < rows_ && col < cols_, "CTM site outside cell");
    detail::require(sites_[size_t(row) * cols_ + col].physical == 2,
                    "Pauli probe requires a qubit site");
    auto env = detail::solve_ctm(*this, chi, iterations, tolerance);
    const auto j = size_t(row) * cols_ + col;
    return local(sites_[j], env.sites[j], env);
}
std::vector<CtmObservable> UnitCellIPEPS::ctmrg_all(unsigned chi, unsigned iterations,
                                                    double tolerance) const {
    for (auto &t : sites_)
        detail::require(t.physical == 2, "ctmrg_all requires a qubit cell");
    auto env = detail::solve_ctm(*this, chi, iterations, tolerance);
    std::vector<CtmObservable> out;
    for (size_t j = 0; j < sites_.size(); j++)
        out.push_back(local(sites_[j], env.sites[j], env));
    return out;
}
CtmDensity UnitCellIPEPS::ctmrg_density(unsigned row, unsigned col, unsigned chi, unsigned iterations,
                                        double tolerance) const {
    detail::require(row < rows_ && col < cols_, "CTM site outside cell");
    const auto j = size_t(row) * cols_ + col;
    const auto &t = sites_[j];
    detail::require(detail::mul(t.physical, t.physical) <= (1u << 20),
                    "CTM density workspace exceeded");
    auto env = detail::solve_ctm(*this, chi, iterations, tolerance);
    const auto &s = env.sites[j];
    const auto rho = density<Eigen::Dynamic>(t, s);
    CtmDensity result;
    result.dimension = t.physical;
    result.hermiticity_error = (rho - rho.adjoint()).norm();
    Matrix h = (rho + rho.adjoint()) * .5;
    Eigen::SelfAdjointEigenSolver<Matrix> spectrum(h, Eigen::EigenvaluesOnly);
    detail::require(spectrum.info() == Eigen::Success, "CTM density diagonalization failed");
    result.min_eigenvalue = spectrum.eigenvalues()[0];
    result.data.resize(h.size());
    Eigen::Map<Matrix>(result.data.data(), t.physical, t.physical) = h.transpose();
    result.residual = env.residual;
    result.iterations = env.iterations;
    result.converged =
        env.converged && result.hermiticity_error < 1e-7 && result.min_eigenvalue >= -5e-9;
    for (auto &c : s.corners)
        result.largest_bond = std::max(result.largest_bond, size_t(std::max(c.rows(), c.cols())));
    return result;
}
} // namespace magicq
