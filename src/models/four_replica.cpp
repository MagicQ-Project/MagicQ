// U(1) brickwork, Haar product input and annealed onset of Xiao and Ryu,
// arXiv:2606.13606v1, Fig. 1(e). These routines contract the replica transfer.
#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <cmath>
#include <magicq/models.hpp>
#include <map>
#include <numeric>
#include <stdexcept>
namespace magicq {
namespace {
using Matrix = Eigen::MatrixXd;
using Vector = Eigen::VectorXd;
constexpr int local = 70;
unsigned weight(unsigned v) {
    unsigned c = 0;
    for (; v; v &= v - 1)
        ++c;
    return c;
}
struct Entry {
    int position;
    std::array<int, 4> ket, bra;
};
struct Link {
    int out, in;
    double coefficient;
};
struct Twirl {
    Vector initial = Vector(local), observable = Vector(local);
    std::vector<Link> links;
    Twirl() {
        std::vector<std::pair<int, int>> basis;
        constexpr double binomial[] = {1, 4, 6, 4, 1};
        for (int y = 0; y < 16; ++y)
            for (int x = 0; x < 16; ++x)
                if (weight(x) == weight(y)) {
                    auto i = basis.size();
                    basis.emplace_back(x, y);
                    initial(i) = 1 / (5 * binomial[weight(x)]);
                    observable(i) =
                        (weight(x) % 2 == 0 && x == y) + (weight(x) % 2 == 0 && x == (15 ^ y));
                }
        // Schur-Weyl invariants: for fixed charge sequences, permute the four kets
        // into four bras. The orthogonal span automatically removes dependent permutations.
        std::map<std::pair<int, int>, std::vector<Entry>> sectors;
        for (int a = 0; a < local; ++a)
            for (int b = 0; b < local; ++b) {
                int q = 0, r = 0;
                Entry e{};
                e.position = a + local * b;
                for (int k = 0; k < 4; ++k) {
                    e.ket[k] = ((basis[a].first >> k) & 1) + 2 * ((basis[b].first >> k) & 1);
                    e.bra[k] = ((basis[a].second >> k) & 1) + 2 * ((basis[b].second >> k) & 1);
                    q = 3 * q + weight(e.ket[k]);
                    r = 3 * r + weight(e.bra[k]);
                }
                sectors[{q, r}].push_back(e);
            }
        for (const auto &item : sectors) {
            const auto &entries = item.second;
            std::vector<Vector> columns;
            std::array<int, 4> perm{0, 1, 2, 3};
            do {
                Vector v(entries.size());
                for (std::size_t i = 0; i < entries.size(); ++i) {
                    bool match = true;
                    for (int k = 0; k < 4; ++k)
                        match &= entries[i].bra[k] == entries[i].ket[perm[k]];
                    v(i) = match ? 1. : 0.;
                }
                for (const auto &basis_col : columns) {
                    double proj = basis_col.dot(v);
                    v -= proj * basis_col;
                }
                if (v.squaredNorm() > 1.e-18) {
                    v.normalize();
                    columns.push_back(std::move(v));
                }
            } while (std::next_permutation(perm.begin(), perm.end()));
            Matrix projection = Matrix::Zero(entries.size(), entries.size());
            for (const auto &v : columns)
                projection.noalias() += v * v.transpose();
            for (std::size_t i = 0; i < entries.size(); ++i)
                for (std::size_t j = 0; j < entries.size(); ++j)
                    if (std::abs(projection(i, j)) > 1.e-13)
                        links.push_back({entries[i].position, entries[j].position, projection(i, j)});
        }
    }
    Matrix dimer(const Vector &local_vector) const {
        Matrix result = Matrix::Zero(local, local);
        for (auto g : links)
            result.data()[g.out] +=
                g.coefficient * local_vector[g.in % local] * local_vector[g.in / local];
        return result;
    }
};
// The spatial transfer is never assembled as a dense 4900 x 4900 matrix.
template <class Apply> double leading(int rows, int cols, Apply apply) {
    Matrix v = Matrix::Ones(rows, cols);
    v.normalize();
    for (unsigned sweep = 0; sweep < 3000; ++sweep) {
        Matrix y = apply(v);
        double lambda = (y.array() * v.array()).sum(), norm = y.norm();
        if (!(norm > 0.))
            throw std::runtime_error("empty spatial transfer");
        if ((y - lambda * v).norm() < 1.e-12 * norm)
            return std::abs(lambda);
        v = y / norm;
    }
    throw std::runtime_error("spatial transfer failed to converge");
}
} // namespace
std::array<double, 4> annealed_brickwork_onset() {
    Twirl w;
    const auto lower = w.dimer(w.initial), upper = w.dimer(w.observable);
    double site0 = w.initial.dot(w.observable);
    double cell1 = w.observable.dot(lower * w.observable);
    double cell2 = leading(local, 1, [&](const Matrix &x) -> Matrix { return lower * (upper * x); });
    double cell3 = leading(local, local, [&](const Matrix &x) -> Matrix {
        Matrix contracted = lower * x * upper.transpose(), output = Matrix::Zero(local, local);
        for (auto g : w.links)
            output(g.in % local, g.out % local) +=
                g.coefficient * contracted(g.in / local, g.out / local);
        return output;
    });
    return {-std::log2(site0), -.5 * std::log2(cell1), -.5 * std::log2(cell2), -.5 * std::log2(cell3)};
}

std::vector<ChargeKernelMoment> diffusive_charge_kernel(unsigned n, unsigned periods) {
    if (n < 4 || n % 2)
        throw std::invalid_argument("periodic brickwork needs at least four, even sites");
    std::vector<double> response(n);
    response[n / 2] = 1;
    std::vector<ChargeKernelMoment> result;
    for (unsigned t = 0;; ++t) {
        double mass = 0, second = 0, fourth = 0;
        for (double g : response) {
            mass += g;
            second += g * g;
            fourth += g * g * g * g;
        }
        const double var = second / 3;
        // Fourth cumulant of the uniform single-spin z in [-1,1] is -2/15.
        result.push_back({t, var, 3 * var * var - (2. / 15) * fourth, mass});
        if (t == periods)
            break;
        for (unsigned off : {0u, 1u})
            for (unsigned i = off; i < n; i += 2) {
                auto j = (i + 1) % n;
                double m = .5 * (response[i] + response[j]);
                response[i] = response[j] = m;
            }
    }
    return result;
}
} // namespace magicq
