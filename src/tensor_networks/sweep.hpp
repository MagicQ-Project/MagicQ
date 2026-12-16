#pragma once
// Internal pieces shared by the MPS sweep algorithms (two-site DMRG, TDVP): operator-MPO
// environments, the local effective Hamiltonian and a Lanczos basis builder.
// Schollwöck, doi:10.1016/j.aop.2010.09.012.
#include "chain.hpp"
#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <array>

namespace magicq::detail::sweep {
using Mat = Eigen::MatrixXcd;
using Vec = Eigen::VectorXcd;
using Env = std::vector<Mat>;
using Slices = std::array<Mat, 2>;

Slices physical(const SiteTensor &a);
Env boundary();
// Absorb MPS site `a` and operator site `w` into a left (from_left) or right environment.
Env advance(const Env &env, const SiteTensor &a, const SiteTensor &w, bool from_left);

struct Action {
    std::size_t left, right;
    unsigned out, in;
    Complex weight;
};
// Effective Hamiltonian on one or two sites between the environments. Vectors are
// blocks of (left bond x right bond) matrices, one block per local physical index
// (s0 + 2 s1 for two sites). The environments must outlive the object.
class Effective {
  public:
    // Two sites with operator tensors a (left) and b (right).
    Effective(const Env &left, const Env &right, const SiteTensor &a, const SiteTensor &b);
    // One site with operator tensor w.
    static Effective one_site(const Env &left, const Env &right, const SiteTensor &w);
    Vec operator()(const Vec &v) const;
    const std::vector<Action>& terms() const { return terms_; }

  private:
    Effective(const Env &left, const Env &right) : left_(left), right_(right) {}
    const Env &left_;
    const Env &right_;
    std::vector<Action> terms_;
};

// Lanczos basis with full reorthogonalization started from a unit vector.
struct Krylov {
    Mat basis;           // first `used` columns are orthonormal
    Eigen::MatrixXd tri; // tridiagonal projection, top-left used x used block
    Eigen::Index used = 0;
    double next_beta = 0;   // norm of the residual after the last basis vector
    bool invariant = false; // the residual vanished: the basis spans an invariant subspace
};
template <class Op>
Krylov lanczos(const Op &h, const Vec &start, Eigen::Index kmax, const char *hermitian_message,
               double ritz_tol = 0.) {
    Krylov k;
    k.basis = Mat(start.size(), kmax);
    k.tri = Eigen::MatrixXd::Zero(kmax, kmax);
    k.basis.col(0) = start;
    for (Eigen::Index j = 0; j < kmax; ++j) {
        Vec w = h(k.basis.col(j));
        auto alpha = k.basis.col(j).dot(w);
        require(std::abs(alpha.imag()) <= 1e-8 * (1 + std::abs(alpha.real())), hermitian_message);
        k.tri(j, j) = alpha.real();
        w -= alpha.real() * k.basis.col(j);
        if (j)
            w -= k.tri(j, j - 1) * k.basis.col(j - 1);
        // Full reorthogonalization suppresses repeated Ritz values for nearly degenerate levels.
        const auto q = k.basis.leftCols(j + 1);
        Vec overlap = q.adjoint() * w;
        w.noalias() -= q * overlap;
        k.used = j + 1;
        double beta = w.norm();
        k.next_beta = beta;
        if (beta < 1e-14 * (1 + std::abs(alpha.real()))) {
            k.invariant = true;
            break;
        }
        if (k.used == kmax)
            break;
        // Periodic cheap residual estimate for a warm-started DMRG solve.
        // Only the explicit residual in lowest() can declare convergence.
        // TDVP uses the complete basis and never takes this branch.
        if (ritz_tol > 0 && start.size() >= 256 && k.used >= 8 && k.used % 4 == 0) {
            Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> small;
            small.computeFromTridiagonal(k.tri.diagonal().head(k.used),
                                         k.tri.diagonal(-1).head(k.used - 1));
            if (small.info() == Eigen::Success &&
                beta * std::abs(small.eigenvectors()(k.used - 1, 0)) <=
                    0.5 * ritz_tol * (1 + std::abs(small.eigenvalues()(0))))
                break;
        }
        k.tri(j + 1, j) = k.tri(j, j + 1) = beta;
        k.basis.col(j + 1) = w / beta;
    }
    return k;
}

// Two-site wave function of sites i, i+1 as an effective-Hamiltonian vector, and back
// to the (2 left) x (2 right) matrix that split_pair factorizes.
Vec pair_vector(const Chain &c, std::size_t i);
Matrix pair_matrix(const Vec &v, std::size_t left, std::size_t right);
// One site as an effective-Hamiltonian vector, and back.
Vec site_vector(const SiteTensor &a);
SiteTensor vector_site(const Vec &v, std::size_t left, std::size_t right);
} // namespace magicq::detail::sweep
