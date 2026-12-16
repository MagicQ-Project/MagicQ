// Vidal canonical B tensors, with prefix occupation as the additive charge.
// See Vidal, doi:10.1103/PhysRevLett.93.040502.
#include "chain.hpp"
#include <Eigen/SVD>
#include <map>

namespace magicq {
namespace {
using namespace detail;
using Bond = std::map<int, std::vector<double>>;
using Blocks = std::map<std::pair<int, int>, Matrix>;
size_t count(const Bond &b, int q) {
    auto i = b.find(q);
    return i == b.end() ? 0 : i->second.size();
}
// The left tensor is reconstructed from the unweighted pair times V, so
// requesting U from the bidiagonal solver wastes work and storage.
Svd right_svd(Matrix a) {
    const auto k = std::min(a.rows, a.cols);
    if (k < 12)
        return svd(std::move(a));
    using Mat = Eigen::MatrixXcd;
    Eigen::Map<const Mat> view(a.data.data(), a.rows, a.cols);
    Eigen::BDCSVD<Mat, Eigen::ComputeThinV> dec(view);
    if (dec.info() != Eigen::Success)
        throw std::runtime_error("charge SVD failed");
    Svd out;
    out.s.assign(dec.singularValues().data(), dec.singularValues().data() + k);
    out.vh = Matrix(k, a.cols);
    Eigen::Map<Mat>(out.vh.data.data(), k, a.cols) = dec.matrixV().adjoint();
    return out;
}
struct Sector {
    size_t l0, r0;
    Matrix bare;
    Svd dec;
    size_t kept = 0;
};
struct Stats {
    double loss = 0;
    size_t peak = 1, sector = 1, parts = 1;
};
void update(Blocks &a, Blocks &b, const Bond &left, Bond &mid, const Bond &right, double tau,
            double delta, Truncation tr, Stats &stats) {
    auto parallel = std::polar(1., -tau * delta / 4);
    auto stay = std::conj(parallel) * std::cos(tau / 2);
    auto swap = std::conj(parallel) * Complex(0, -std::sin(tau / 2));
    std::map<int, Sector> sectors;
    // A stored block maps charge l to l+s. Both gate outputs share the same outer charges.
    for (const auto &[key, x] : a) {
        auto [l, s] = key;
        for (int t = 0; t < 2; ++t) {
            auto j = b.find({l + s, t});
            if (j == b.end())
                continue;
            auto xy = gemm(x, j->second);
            for (int u = 0; u < 2; ++u) {
                int v = s + t - u;
                if (v < 0 || v > 1)
                    continue;
                auto z = s == t ? parallel : (s == u ? stay : swap);
                if (z == Complex{})
                    continue;
                int q = l + u;
                auto &w = sectors[q];
                if (!w.bare.rows) {
                    w.l0 = count(left, q);
                    w.r0 = count(right, q);
                    w.bare = Matrix(w.l0 + count(left, q - 1), w.r0 + count(right, q + 1));
                }
                for (size_t k = 0; k < xy.cols; k++)
                    for (size_t h = 0; h < xy.rows; h++)
                        w.bare(h + u * w.l0, k + v * w.r0) += z * xy(h, k);
            }
        }
    }
    std::vector<std::pair<double, int>> values;
    double total = 0;
    for (auto &[q, w] : sectors) {
        auto m = w.bare;
        for (int s = 0; s < 2; s++) {
            auto k = left.find(q - s);
            if (k == left.end())
                continue;
            for (size_t j = 0; j < m.cols; j++)
                for (size_t i = 0; i < k->second.size(); i++)
                    m(i + s * w.l0, j) *= k->second[i];
        }
        w.dec = right_svd(std::move(m));
        for (auto x : w.dec.s) {
            values.emplace_back(x, q);
            total += x * x;
        }
    }
    require(total > 0 && std::isfinite(total), "empty charge spectrum");
    std::sort(values.rbegin(), values.rend());
    double loss = 0;
    while (values.size() > 1) {
        double d = values.back().first;
        d *= d;
        if (values.size() <= tr.max_bond && loss + d > tr.cutoff * total)
            break;
        loss += d;
        values.pop_back();
    }
    double norm = 0;
    for (auto [s, q] : values) {
        sectors.at(q).kept++;
        norm += s * s;
    }
    norm = std::sqrt(norm);
    stats.loss += loss / total;
    stats.peak = std::max(stats.peak, values.size());
    a.clear();
    b.clear();
    mid.clear();
    for (auto &[q, w] : sectors) {
        auto r = w.kept;
        if (!r)
            continue;
        auto &lambda = mid[q];
        stats.sector = std::max(stats.sector, r);
        for (size_t k = 0; k < r; k++)
            lambda.push_back(w.dec.s[k] / norm);
        Matrix vh(r, w.bare.cols);
        for (size_t j = 0; j < vh.cols; j++)
            for (size_t k = 0; k < r; k++)
                vh(k, j) = w.dec.vh(k, j);
        // Reconstruct the left B without inverting small Schmidt coefficients.
        auto y = gemm(w.bare, vh, false, true);
        for (int s = 0; s < 2; s++) {
            auto l = count(left, q - s), h = count(right, q + s);
            if (l) {
                auto &x = a[{q - s, s}];
                x = Matrix(l, r);
                for (size_t k = 0; k < r; k++)
                    for (size_t i = 0; i < l; i++)
                        x(i, k) = y(i + s * w.l0, k) / norm;
            }
            if (h) {
                auto &x = b[{q, s}];
                x = Matrix(r, h);
                for (size_t j = 0; j < h; j++)
                    for (size_t k = 0; k < r; k++)
                        x(k, j) = vh(k, j + s * w.r0);
            }
        }
    }
    stats.parts = std::max(stats.parts, mid.size());
}
// A truncated neighbour can spoil canonical form. Restore it sector by
// sector before expansion, avoiding two cubic dense sweeps on the return path.
void canonicalize(std::vector<Blocks> &sites, std::vector<Bond> &bonds) {
    for (size_t i = sites.size() - 1; i > 0; --i) {
        Bond next;
        for (const auto &[q, weights] : bonds[i]) {
            size_t width = 0;
            for (int s = 0; s < 2; s++)
                if (sites[i].count({q, s}))
                    width += sites[i].at({q, s}).cols;
            if (!width) {
                for (int s = 0; s < 2; s++)
                    sites[i - 1].erase({q - s, s});
                continue;
            }
            Matrix packed(weights.size(), width);
            size_t pos = 0;
            for (int s = 0; s < 2; s++) {
                auto it = sites[i].find({q, s});
                if (it == sites[i].end())
                    continue;
                const auto &x = it->second;
                require(x.rows == packed.rows, "inconsistent sector size");
                std::copy(x.data.begin(), x.data.end(), packed.data.begin() + pos);
                pos += x.data.size();
            }
            auto [l, r] = orthogonal_split(packed, true);
            next[q].resize(r.rows);
            pos = 0;
            for (int s = 0; s < 2; s++) {
                auto parent = sites[i - 1].find({q - s, s});
                if (parent != sites[i - 1].end())
                    parent->second = gemm(parent->second, l);
                auto it = sites[i].find({q, s});
                if (it == sites[i].end())
                    continue;
                auto &x = it->second;
                x = Matrix(r.rows, x.cols);
                std::copy_n(r.data.begin() + pos, x.data.size(), x.data.begin());
                pos += x.data.size();
            }
        }
        bonds[i] = std::move(next);
    }
    double norm = 0;
    for (auto &item : sites.front())
        for (auto z : item.second.data)
            norm += std::norm(z);
    require(norm > 0 && std::isfinite(norm), "zero or nonfinite U(1) state");
    norm = std::sqrt(norm);
    for (auto &item : sites.front())
        for (auto &z : item.second.data)
            z /= norm;
}
size_t offset(const Bond &b, int q) {
    size_t n = 0;
    for (const auto &[k, v] : b)
        if (k < q)
            n += v.size();
    return n;
}
} // namespace
ChargeEvolution tebd_u1(const std::string &bits, double dt, unsigned steps, double delta,
                        double exchange, Truncation tr) {
    size_t n = bits.size();
    require(n >= 2 && n < 1000000 && bits.find_first_not_of("01") == std::string::npos,
            "expected binary chain");
    require(steps && std::isfinite(dt * exchange) && std::isfinite(delta) &&
                std::isfinite(dt * exchange * delta) && tr.max_bond && tr.cutoff >= 0 && tr.cutoff < 1,
            "invalid evolution parameters");
    std::vector<Bond> bonds(n + 1);
    std::vector<Blocks> sites(n);
    int q = 0;
    bonds[0][0] = {1};
    for (size_t i = 0; i < n; i++) {
        int s = bits[i] - '0';
        auto &x = sites[i][{q, s}];
        x = Matrix(1, 1);
        x(0, 0) = 1;
        q += s;
        bonds[i + 1][q] = {1};
    }
    Stats st;
    auto layer = [&](size_t p, double t) {
        for (size_t i = p; i + 1 < n; i += 2)
            update(sites[i], sites[i + 1], bonds[i], bonds[i + 1], bonds[i + 2], t, delta, tr, st);
    };
    double tau = dt * exchange;
    layer(0, tau / 2);
    for (unsigned k = 0; k < steps; k++) {
        layer(1, tau);
        layer(0, k + 1 == steps ? tau / 2 : tau);
    }
    canonicalize(sites, bonds);
    Chain c;
    for (size_t i = 0; i < n; i++) {
        auto x = site(offset(bonds[i], n + 1), 2, offset(bonds[i + 1], n + 1));
        for (const auto &[key, m] : sites[i]) {
            auto [l, s] = key;
            auto p = offset(bonds[i], l), r = offset(bonds[i + 1], l + s);
            for (size_t j = 0; j < m.cols; j++)
                for (size_t h = 0; h < m.rows; h++)
                    at(x, h + p, s, j + r) = m(h, j);
        }
        c.push_back(std::move(x));
    }
    validate_chain(c, 2);
    auto state = MPS::product("0");
    state.sites_ = std::move(c);
    state.center_ = 0;
    return {std::move(state), st.loss, st.peak, st.sector, st.parts};
}
} // namespace magicq
