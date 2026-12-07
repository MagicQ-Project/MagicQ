#include "detail.hpp"
#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <Eigen/QR>
#include <Eigen/SVD>

namespace magicq::detail {
using EMatrix = Eigen::Matrix<Complex, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>;
using ConstView = Eigen::Map<const EMatrix>;
using View = Eigen::Map<EMatrix>;
Matrix gemm(const Matrix &a, const Matrix &b, bool adj_a, bool adj_b) {
    const auto m = adj_a ? a.cols : a.rows, n = adj_b ? b.rows : b.cols, k = adj_a ? a.rows : a.cols;
    require(k == (adj_b ? b.cols : b.rows), "incompatible matrix product");
    ConstView left(a.data.data(), a.rows, a.cols), right(b.data.data(), b.rows, b.cols);
    Matrix c(m, n);
    View product(c.data.data(), m, n);
    if (adj_a && adj_b)
        product.noalias() = left.adjoint() * right.adjoint();
    else if (adj_a)
        product.noalias() = left.adjoint() * right;
    else if (adj_b)
        product.noalias() = left * right.adjoint();
    else
        product.noalias() = left * right;
    return c;
}
std::pair<Matrix, Matrix> orthogonal_split(const Matrix &a, bool orthonormal_rows) {
    ConstView input(a.data.data(), a.rows, a.cols);
    EMatrix oriented = orthonormal_rows ? EMatrix(input.adjoint()) : EMatrix(input);
    const Eigen::Index k = std::min(oriented.rows(), oriented.cols());
    Eigen::HouseholderQR<EMatrix> qr(oriented);
    EMatrix q = qr.householderQ() * EMatrix::Identity(oriented.rows(), k);
    EMatrix r = qr.matrixQR().topRows(k).template triangularView<Eigen::Upper>();
    Matrix left(a.rows, k), right(k, a.cols);
    if (orthonormal_rows) {
        View(left.data.data(), a.rows, k) = r.adjoint();
        View(right.data.data(), k, a.cols) = q.adjoint();
    } else {
        View(left.data.data(), a.rows, k) = q;
        View(right.data.data(), k, a.cols) = r;
    }
    return {std::move(left), std::move(right)};
}
Svd svd(Matrix a, bool vectors) {
    require(a.rows > 0 && a.cols > 0, "empty SVD");
    ConstView input(a.data.data(), a.rows, a.cols);
    const auto k = std::min(a.rows, a.cols);
    auto factors = [&](const auto &solver) {
        if (solver.info() != Eigen::Success)
            throw std::runtime_error("Eigen SVD failed");
        Svd r;
        r.s.resize(k);
        if (vectors) {
            r.u = Matrix(a.rows, k);
            r.vh = Matrix(k, a.cols);
            View(r.u.data.data(), a.rows, k) = solver.matrixU();
            View(r.vh.data.data(), k, a.cols) = solver.matrixV().adjoint();
        }
        std::copy_n(solver.singularValues().data(), k, r.s.data());
        return r;
    };
    constexpr int thin = Eigen::ComputeThinU | Eigen::ComputeThinV;
    // Divide-and-conquer bidiagonal SVD for the larger Schmidt problems.
    // The smaller Jacobi problems avoid the bidiagonalization startup cost.
    if (k >= 16 || (k >= 8 && std::max(a.rows, a.cols) >= 2 * k)) {
        if (vectors)
            return factors(Eigen::BDCSVD<EMatrix, thin>(input));
        return factors(Eigen::BDCSVD<EMatrix>(input));
    }
    if (vectors)
        return factors(Eigen::JacobiSVD<EMatrix, Eigen::ColPivHouseholderQRPreconditioner | thin>(input));
    return factors(Eigen::JacobiSVD<EMatrix>(input));
}
Eigensystem eigen(unsigned n, const Amplitudes &input, bool vectors) {
    return eigen(n, input.data(), input.size(), vectors);
}
Eigensystem eigen(unsigned n, const Complex *input, std::size_t size, bool vectors) {
    auto d = dim(n);
    require(size == mul(d, d), "Hamiltonian or density matrix has the wrong shape");
    finite(input, size);
    EMatrix matrix(d, d);
    for (std::size_t i = 0; i < d; ++i)
        for (std::size_t j = 0; j < d; ++j) {
            require(std::abs(input[i * d + j] - std::conj(input[j * d + i])) < 1e-10,
                    "matrix must be Hermitian");
            matrix(i, j) = input[i * d + j];
        }
    Eigen::SelfAdjointEigenSolver<EMatrix> solver(matrix, vectors ? Eigen::ComputeEigenvectors
                                                                 : Eigen::EigenvaluesOnly);
    if (solver.info() != Eigen::Success)
        throw std::runtime_error("Eigen Hermitian eigensolver failed");
    Eigensystem r{std::vector<double>(d), {}};
    std::copy_n(solver.eigenvalues().data(), d, r.values.data());
    if (vectors) {
        r.vectors = Matrix(d, d);
        View(r.vectors.data.data(), d, d) = solver.eigenvectors();
    }
    return r;
}
double entropy_bits(const std::vector<double> &probabilities) {
    double entropy = 0;
    for (double p : probabilities)
        if (p > 0)
            entropy -= p * std::log2(std::min(1., p));
    return entropy;
}
double frob(const Matrix &m) {
    double sum = 0;
    for (auto v : m.data)
        sum += std::norm(v);
    return sum;
}
void check_sites(unsigned n, const std::vector<unsigned> &sites) {
    std::vector<bool> used(n);
    for (auto s : sites) {
        require(s < n && !used[s], "qubit indices must be different and in range");
        used[s] = true;
    }
}
std::size_t extract(std::size_t bits, const std::vector<unsigned> &sites) {
    std::size_t result = 0;
    for (std::size_t j = 0; j < sites.size(); ++j)
        result |= ((bits >> sites[j]) & 1) << j;
    return result;
}
} // namespace magicq::detail
