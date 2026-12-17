// Stabilizer-polytope l1 robustness with the free value 1: Howard and
// Campbell, doi:10.1103/PhysRevLett.118.090501. Enumeration and LP are native C++.
#include <magicq/magic.hpp>
#include "core/detail.hpp"
#include <Eigen/Core>
#include <Eigen/LU>
#include <Eigen/QR>
#include <limits>
#include <map>
#include <numeric>

namespace magicq {
using namespace detail;
namespace {
struct Group {
    std::vector<unsigned> members, generators;
};
std::vector<std::vector<signed char>> stabilizer_vertices(unsigned n) {
    const unsigned d = 1u << n, mask = d - 1;
    auto commutes = [&](unsigned a, unsigned b) {
        return ((pop((a & mask) & (b >> n)) + pop((b & mask) & (a >> n))) & 1) == 0;
    };
    std::vector<Group> groups = {{{0}, {}}};
    for (unsigned step = 0; step < n; ++step) {
        std::map<std::vector<unsigned>, std::vector<unsigned>> next;
        for (const auto &g : groups)
            for (unsigned v = 1; v < d * d; ++v) {
                if (std::binary_search(g.members.begin(), g.members.end(), v))
                    continue;
                if (!std::all_of(g.generators.begin(), g.generators.end(),
                                 [&](auto u) { return commutes(u, v); }))
                    continue;
                auto key = g.members;
                for (auto x : g.members)
                    key.push_back(x ^ v);
                std::sort(key.begin(), key.end());
                if (!next.count(key)) {
                    auto basis = g.generators;
                    basis.push_back(v);
                    next.emplace(std::move(key), std::move(basis));
                }
            }
        groups.clear();
        for (auto &item : next)
            groups.push_back({item.first, std::move(item.second)});
    }
    std::vector<std::vector<signed char>> vertices;
    for (const auto &g : groups)
        for (unsigned eig = 0; eig < d; ++eig) {
            std::vector<signed char> row(d * d);
            for (unsigned subset = 0; subset < d; ++subset) {
                unsigned a = 0, phase = 2 * pop(subset & eig);
                for (unsigned j = 0; j < n; ++j)
                    if (subset & (1u << j)) {
                        auto b = g.generators[j], c = a ^ b;
                        phase += pop((a & mask) & (a >> n)) + pop((b & mask) & (b >> n)) -
                                 pop((c & mask) & (c >> n)) + 2 * pop((a >> n) & (b & mask));
                        a = c;
                    }
                row[a] = (phase & 2) ? -1 : 1;
            }
            vertices.push_back(std::move(row));
        }
    return vertices;
}
// Work in the primal dictionary. At three qubits there are 64 equality rows
// and 1080 stabilizer vertices. Refactoring a 64-by-64 basis avoids drift in
// the much larger, highly degenerate dual tableau.
struct Dictionary {
    Eigen::MatrixXd columns;
    Eigen::VectorXi initial;
    explicit Dictionary(unsigned n) {
        const auto vertices = stabilizer_vertices(n);
        const Eigen::Index rows = vertices.front().size();
        columns.resize(rows, vertices.size());
        for (std::size_t j = 0; j < vertices.size(); ++j)
            for (Eigen::Index i = 0; i < rows; ++i)
                columns(i, j) = vertices[j][i];
        Eigen::ColPivHouseholderQR<Eigen::MatrixXd> qr(columns);
        require(qr.rank() == rows, "incomplete stabilizer dictionary");
        initial = qr.colsPermutation().indices().head(rows);
    }
};
bool leaves_first(Eigen::Index a, Eigen::Index b, const Eigen::VectorXd &x, const Eigen::VectorXd &dir,
                  const Eigen::MatrixXd &inverse) {
    const double ra = std::max(0., x(a)) / dir(a), rb = std::max(0., x(b)) / dir(b),
                 tol = 1e-12 * (1 + std::max(ra, rb));
    if (std::abs(ra - rb) > tol)
        return ra < rb;
    // Symbolic lexicographic perturbation resolves degenerate ratio ties.
    for (Eigen::Index j = 0; j < inverse.cols(); ++j) {
        double u = inverse(a, j) / dir(a), v = inverse(b, j) / dir(b);
        if (std::abs(u - v) > 1e-12 * (1 + std::max(std::abs(u), std::abs(v))))
            return u < v;
    }
    return a < b;
}
double solve_robustness(const Dictionary &dict, const std::vector<double> &values) {
    using namespace Eigen;
    const Map<const VectorXd> rhs(values.data(), values.size());
    const Index n = rhs.size();
    MatrixXd basis(n, n);
    for (Index j = 0; j < n; ++j)
        basis.col(j) = dict.columns.col(dict.initial(j));
    const VectorXd signed_start = basis.partialPivLu().solve(rhs);
    for (Index j = 0; j < n; ++j)
        if (signed_start(j) < 0)
            basis.col(j) *= -1.;
    for (unsigned step = 0; step < 20000; ++step) {
        const MatrixXd inverse = basis.partialPivLu().inverse();
        const VectorXd x = inverse * rhs;
        const VectorXd dual = inverse.colwise().sum().transpose();
        const VectorXd correlations = dict.columns.transpose() * dual;
        Index entering = 0;
        const double max_abs = correlations.cwiseAbs().maxCoeff(&entering);
        const double primal = x.cwiseAbs().sum();
        const double lower = dual.dot(rhs) / std::max(1., max_abs);
        if (max_abs <= 1 + 2e-10 || primal <= 1 + 1e-12) {
            // Trace one gives a separate universal dual lower bound of one.
            const double certified_lower = std::max(1., lower);
            if (x.minCoeff() < -1e-8 || (basis * x - rhs).lpNorm<Infinity>() > 1e-8 ||
                primal - certified_lower > 2e-8 * (1 + primal))
                throw std::runtime_error("robustness primal-dual certificate failed");
            return std::max(1., primal);
        }
        VectorXd column = dict.columns.col(entering);
        if (correlations(entering) < 0)
            column = -column;
        const VectorXd direction = inverse * column;
        // Near a degenerate vertex, cancellation can make a true zero
        // direction look positive. Bound the roundoff scale by the largest
        // inverse row norm, since every signed column has entries in {-1,0,1}.
        // A spurious pivot can otherwise replace a column by a dependent one.
        const double pivot_tolerance =
            std::max(1e-11, n * std::numeric_limits<double>::epsilon() *
                                inverse.cwiseAbs().rowwise().sum().maxCoeff());
        Index leaving = -1;
        for (Index i = 0; i < n; ++i)
            if (direction(i) > pivot_tolerance &&
                (leaving < 0 || leaves_first(i, leaving, x, direction, inverse)))
                leaving = i;
        if (leaving < 0)
            throw std::runtime_error("robustness LP has no feasible pivot");
        basis.col(leaving) = column;
    }
    throw std::runtime_error("robustness LP iteration limit");
}
} // namespace
double robustness(const Density &state) {
    auto n = state.qubits();
    require(
        n <= 3,
        "exact robustness supports up to three qubits; use a marginal or witness2 for larger states");
    if (n == 0)
        return 1;
    if (n == 1)
        return std::max(1.0, std::abs(pauli_expectation(state, 1, 0)) +
                                 std::abs(pauli_expectation(state, 1, 1)) +
                                 std::abs(pauli_expectation(state, 0, 1)));
    unsigned d = 1u << n;
    std::vector<double> r(d * d);
    pauli_blocks(state, [&](auto x, const auto &row) {
        for (unsigned z = 0; z < d; ++z)
            r[x + d * z] = row[z];
    });
    static const Dictionary two(2);
    if (n == 2)
        return solve_robustness(two, r);
    static const Dictionary three(3);
    return solve_robustness(three, r);
}
} // namespace magicq
