// Finite periodic TFIM observable in Liu & Clark, arXiv:2405.19577v4,
// Fig. 5(a). This independent free-fermion estimator uses sequential draws
// from a projection DPP (Hough et al., arXiv:math/0503110).
#include <Eigen/Core>
#include <algorithm>
#include <cmath>
#include <magicq/models.hpp>
#include <stdexcept>
namespace magicq {
GaussianMoment ising_ring_moment(unsigned n, double h, std::size_t shots, std::uint64_t seed) {
    if (n < 2 || n % 2 || n > 256 || !std::isfinite(h) || h < 0 || shots < 2)
        throw std::invalid_argument(
            "Ising sampler needs 2..256 even sites, h>=0, and at least two draws");
    // Even parity gives antiperiodic Jordan-Wigner momenta. G is the a-b Majorana covariance.
    Eigen::MatrixXd g(n, n);
    for (unsigned i = 0; i < n; ++i)
        for (unsigned j = 0; j < n; ++j) {
            double value = 0;
            for (unsigned m = 0; m < n; ++m) {
                double k = std::acos(-1.) * (2 * m + 1) / n;
                double x = h - std::cos(k), y = -std::sin(k), dist = int(i) - int(j);
                value += (x * std::cos(k * dist) - y * std::sin(k * dist)) / std::hypot(x, y);
            }
            g(i, j) = value / n;
        }
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> uniform(0, 1);
    double mean = 0, m2 = 0;
    Eigen::MatrixXd kernel(n, n);
    Eigen::VectorXd column(n);
    std::vector<unsigned> rows;
    rows.reserve(n);
    for (std::size_t draw = 1; draw <= shots; ++draw) {
        rows.clear();
        for (unsigned i = 0; i < n; ++i)
            if (rng() & 1)
                rows.push_back(i);
        // Complementary minors of an orthogonal matrix have equal absolute values.
        if (rows.size() > n / 2) {
            std::vector<unsigned> complement;
            for (unsigned i = 0; i < n; ++i)
                if (!std::binary_search(rows.begin(), rows.end(), i))
                    complement.push_back(i);
            rows.swap(complement);
        }
        kernel.setZero();
        for (unsigned i : rows)
            kernel.selfadjointView<Eigen::Lower>().rankUpdate(g.row(i).transpose());
        double determinant_squared = 1;
        for (std::size_t left = rows.size(); left > 0; --left) {
            double sum = kernel.diagonal().cwiseMax(0.).sum(), threshold = uniform(rng) * sum;
            unsigned j = 0;
            while (j + 1 < n && threshold >= std::max(0., kernel(j, j)))
                threshold -= std::max(0., kernel(j, j)), ++j;
            const double pivot = kernel(j, j);
            if (!(pivot > 0))
                throw std::runtime_error("invalid DPP probability");
            determinant_squared *= pivot;
            for (unsigned i = 0; i < n; ++i)
                column[i] = kernel(std::max(i, j), std::min(i, j));
            kernel.selfadjointView<Eigen::Lower>().rankUpdate(column, -1 / pivot);
            kernel(j, j) = 0.;
        }
        double delta = determinant_squared - mean;
        mean += delta / draw;
        m2 += delta * (determinant_squared - mean);
    }
    return {mean, std::sqrt(m2 / (double(shots) * (shots - 1)))};
}
Gate haar_charge_gate(unsigned first, unsigned second, std::mt19937_64 &random) {
    std::normal_distribution<double> normal;
    std::uniform_real_distribution<double> angle(0, 2 * std::acos(-1.));
    Complex a(normal(random), normal(random)), b(normal(random), normal(random));
    double norm = std::sqrt(std::norm(a) + std::norm(b));
    a /= norm;
    b /= norm;
    Complex phase = std::polar(1., angle(random));
    Amplitudes u(16);
    u[0] = std::polar(1., angle(random));
    u[15] = std::polar(1., angle(random));
    u[5] = a;
    u[9] = b;
    u[6] = -phase * std::conj(b);
    u[10] = phase * std::conj(a);
    return Gate({first, second}, std::move(u));
}
} // namespace magicq
