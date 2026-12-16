// Isotropic corner transfer matrix renormalization, Nishino and Okunishi,
// doi:10.1143/JPSJ.65.891. One corner and one edge suffice under C4v.
#include "core/detail.hpp"
#include <Eigen/Eigenvalues>
#include <magicq/peps.hpp>
#include <numeric>
namespace magicq {
using detail::require;
IPEPS::IPEPS(PepsTensor a) : site_(std::move(a)) {
    const auto &t = site_;
    auto d = t.up;
    require(d >= 1 && d <= 3 && d == t.down && d == t.left && d == t.right && t.physical == 2 &&
                t.data.size() == 2 * d * d * d * d,
            "expected (D,D,D,D,2), D=1..3");
    detail::finite(t.data);
    double scale = 0;
    for (auto z : t.data) {
        require(z.imag() == 0, "expected real C4v tensor");
        scale = std::max(scale, std::abs(z.real()));
    }
    require(scale > 0, "zero iPEPS");
    for (auto &z : site_.data)
        z /= scale;
    auto get = [&](size_t u, size_t l, size_t b, size_t r, size_t s) {
        return t.data[((((u * d + l) * d + b) * d + r) * 2 + s)].real();
    };
    for (size_t u = 0; u < d; u++)
        for (size_t l = 0; l < d; l++)
            for (size_t b = 0; b < d; b++)
                for (size_t r = 0; r < d; r++)
                    for (int s = 0; s < 2; s++) {
                        auto v = get(u, l, b, r, s);
                        require(std::abs(v - get(l, b, r, u, s)) < 1e-12 &&
                                    std::abs(v - get(u, r, b, l, s)) < 1e-12,
                                "iPEPS tensor must have C4v symmetry");
                    }
}
IPEPS IPEPS::ising(double k, double h) {
    require(k >= 0 && k <= 100 && std::isfinite(h) && std::abs(h) <= 100,
            "invalid classical Ising parameters");
    // Squaring the wave function gives classical weight exp(K sum zz + h sum z).
    double a = std::sqrt(std::cosh(k / 2)), b = std::sqrt(std::sinh(k / 2));
    PepsTensor t{2, 2, 2, 2, 2, {}};
    for (unsigned i = 0; i < 16; i++)
        for (int s : {1, -1}) {
            double v = std::exp(h * s / 2);
            for (int j = 0; j < 4; j++)
                v *= i & (1 << j) ? s * b : a;
            t.data.emplace_back(v);
        }
    return IPEPS(std::move(t));
}
CornerResult IPEPS::ctmrg(unsigned chi, unsigned iterations, double tol) const {
    using M = Eigen::MatrixXd;
    const unsigned d = site_.up, q = d * d;
    require(chi && chi <= 2048 / q && iterations && iterations <= 100000 && tol > 0 &&
                std::isfinite(tol),
            "invalid corner settings");
    auto index = [=](unsigned u, unsigned l, unsigned b, unsigned r) {
        return ((u * q + l) * q + b) * q + r;
    };
    std::vector<double> w(q * q * q * q), wx(w.size()), wz(w.size());
    for (unsigned u = 0; u < q; u++)
        for (unsigned l = 0; l < q; l++)
            for (unsigned b = 0; b < q; b++)
                for (unsigned r = 0; r < q; r++) {
                    auto i = index(u, l, b, r);
                    auto pair = [&](unsigned x) { return x / d; };
                    auto j = 2 * (((pair(u) * d + pair(l)) * d + pair(b)) * d + pair(r));
                    auto k = 2 * (((u % d * d + l % d) * d + b % d) * d + r % d);
                    auto &v = site_.data;
                    double a = v[j].real(), c = v[j + 1].real(), f = v[k].real(), g = v[k + 1].real();
                    w[i] = a * f + c * g;
                    wx[i] = a * g + c * f;
                    wz[i] = a * f - c * g;
                }
    M corner = M::Ones(1, 1);
    std::vector<M> edge(q, M::Zero(1, 1));
    for (unsigned i = 0; i < d; i++)
        edge[i * (d + 1)](0, 0) = 1;
    Eigen::VectorXd prev = Eigen::VectorXd::Zero(chi);
    CornerResult out{};
    for (unsigned step = 1; step <= iterations; step++) {
        auto n = corner.rows();
        M enlarged = M::Zero(n * q, n * q);
        for (unsigned u = 0; u < q; u++)
            for (unsigned l = 0; l < q; l++) {
                M v = edge[u] * corner * edge[l];
                for (unsigned b = 0; b < q; b++)
                    for (unsigned r = 0; r < q; r++) {
                        double a = w[index(u, l, b, r)];
                        if (a != 0)
                            enlarged.block(r * n, b * n, n, n) += a * v;
                    }
            }
        Eigen::SelfAdjointEigenSolver<M> eig(enlarged);
        require(eig.info() == Eigen::Success, "corner eigensolver failed");
        std::vector<int> order(n * q);
        std::iota(order.begin(), order.end(), 0);
        auto mag = [&](int i) { return std::abs(eig.eigenvalues()(i)); };
        std::sort(order.begin(), order.end(), [&](int a, int b) { return mag(a) > mag(b); });
        double scale = mag(order.front());
        require(scale > 0 && std::isfinite(scale), "singular corner");
        unsigned m = 0;
        while (m < chi && m < order.size() && mag(order[m]) > 1e-14 * scale)
            ++m;
        M p(n * q, m);
        corner = M::Zero(m, m);
        Eigen::VectorXd spec = Eigen::VectorXd::Zero(chi);
        for (unsigned i = 0; i < m; i++) {
            p.col(i) = eig.eigenvectors().col(order[i]);
            corner(i, i) = eig.eigenvalues()(order[i]) / scale;
            spec(i) = std::abs(corner(i, i));
        }
        std::vector<M> next(q, M::Zero(m, m));
        double norm = 0;
        for (unsigned b = 0; b < q; b++) {
            M v = M::Zero(n * q, m);
            for (unsigned l = 0; l < q; l++)
                for (unsigned r = 0; r < q; r++) {
                    M t = M::Zero(n, n);
                    for (unsigned u = 0; u < q; u++)
                        t += w[index(u, l, b, r)] * edge[u];
                    v.middleRows(l * n, n).noalias() += t * p.middleRows(r * n, n);
                }
            M e = p.transpose() * v;
            next[b] = (e + e.transpose()) * .5;
            norm = std::max(norm, next[b].norm());
        }
        require(norm > 0 && std::isfinite(norm), "singular edge");
        for (auto &e : next)
            e /= norm;
        edge.swap(next);
        // Spectrum alone is insensitive to changes of the edge at chi=1.
        double z = 0, x = 0, den = 0;
        std::vector<M> half;
        for (auto &a : edge)
            for (auto &b : edge)
                half.emplace_back(corner * a * corner * b);
        for (unsigned u = 0; u < q; u++)
            for (unsigned l = 0; l < q; l++)
                for (unsigned b = 0; b < q; b++)
                    for (unsigned r = 0; r < q; r++) {
                        auto i = index(u, l, b, r);
                        double env = (half[u * q + l].cwiseProduct(half[b * q + r].transpose())).sum();
                        den += w[i] * env;
                        z += wz[i] * env;
                        x += wx[i] * env;
                    }
        require(den > 0 && std::isfinite(den) && std::isfinite(x / den) && std::isfinite(z / den),
                "invalid environment norm");
        double diff =
            std::max({(spec - prev).norm(), std::abs(out.x - x / den), std::abs(out.z - z / den)});
        out = {x / den, z / den, diff, step, m, step >= 3 && diff < tol};
        if (out.converged)
            break;
        prev = spec;
    }
    return out;
}
} // namespace magicq
