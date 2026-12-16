// Finite square-lattice XXZ. Symmetric four-colour edge splitting.
// Thin QR removes the three spectator legs before each two-site SVD.
#include "core/detail.hpp"
#include <magicq/peps.hpp>

namespace magicq {
namespace {
using namespace detail;
struct Layout {
    size_t bond, outer, stride;
    size_t index(size_t i, size_t j, size_t s) const {
        return ((i / stride * bond + j) * stride + i % stride) * 2 + s;
    }
    Matrix pack(const PepsTensor &t) const {
        Matrix a(outer, 2 * bond);
        for (size_t i = 0; i < outer; i++)
            for (size_t j = 0; j < bond; j++)
                for (size_t s = 0; s < 2; s++)
                    a(i, 2 * j + s) = t.data[index(i, j, s)];
        return a;
    }
    void unpack(PepsTensor &t, const Matrix &a) {
        bond = a.cols / 2;
        t.data.resize(a.data.size());
        for (size_t i = 0; i < outer; i++)
            for (size_t j = 0; j < bond; j++)
                for (size_t s = 0; s < 2; s++)
                    t.data[index(i, j, s)] = a(i, 2 * j + s);
    }
};
double gate(PepsTensor &a, PepsTensor &b, bool vertical, double tau, double delta, size_t cap,
            double cutoff, size_t &peak) {
    auto &da = vertical ? a.down : a.right;
    auto &db = vertical ? b.up : b.left;
    Layout x{da, a.data.size() / 2 / da, vertical ? a.right : 1},
        y{db, b.data.size() / 2 / db, vertical ? b.left * b.down * b.right : b.down * b.right};
    require(da <= 256 && a.data.size() <= (1u << 24) && b.data.size() <= (1u << 24),
            "grid update workspace exceeded");
    auto [qa, ra] = orthogonal_split(x.pack(a), false);
    auto [qb, rb] = orthogonal_split(y.pack(b), false);
    Matrix theta(2 * ra.rows, 2 * rb.rows);
    auto par = std::polar(1., -tau * delta / 4);
    auto stay = std::conj(par) * std::cos(tau / 2),
         flip = std::conj(par) * Complex(0, -std::sin(tau / 2));
    for (size_t i = 0; i < ra.rows; i++)
        for (size_t j = 0; j < rb.rows; j++)
            for (size_t k = 0; k < da; k++)
                for (size_t s = 0; s < 2; s++)
                    for (size_t t = 0; t < 2; t++) {
                        auto v = ra(i, 2 * k + s) * rb(j, 2 * k + t);
                        theta(2 * i + s, 2 * j + t) += (s == t ? par : stay) * v;
                        if (s != t)
                            theta(2 * i + t, 2 * j + s) += flip * v;
                    }
    auto dec = svd(std::move(theta));
    double total = 0, loss = 0;
    for (auto s : dec.s)
        total += s * s;
    require(total > 0 && std::isfinite(total), "invalid local tensor norm");
    size_t r = dec.s.size();
    while (r > 1) {
        double d = dec.s[r - 1] * dec.s[r - 1];
        if (r <= cap && loss + d > cutoff * total)
            break;
        loss += d;
        --r;
    }
    Matrix left(ra.rows, 2 * r), right(rb.rows, 2 * r);
    for (size_t k = 0; k < r; k++) {
        auto scale = std::sqrt(dec.s[k]);
        for (size_t i = 0; i < ra.rows; i++)
            for (size_t s = 0; s < 2; s++)
                left(i, 2 * k + s) = dec.u(2 * i + s, k) * scale;
        for (size_t i = 0; i < rb.rows; i++)
            for (size_t s = 0; s < 2; s++)
                right(i, 2 * k + s) = dec.vh(k, 2 * i + s) * scale;
    }
    require(mul(2 * r, std::max(x.outer, y.outer)) <= (1u << 24), "grid output tensor too large");
    x.unpack(a, gemm(qa, left));
    y.unpack(b, gemm(qb, right));
    da = db = r;
    peak = std::max(peak, r);
    return loss / total;
}
} // namespace
GridEvolution tebd_2d(const PEPS &initial, double dt, unsigned steps, size_t cap, double delta,
                      double cutoff) {
    require(steps && std::isfinite(dt) && std::isfinite(delta) && std::isfinite(dt * delta) &&
                cap > 0 && cap <= 256 && cutoff >= 0 && cutoff < 1,
            "invalid grid evolution settings");
    auto sites = initial.tensors();
    unsigned rows = initial.rows(), cols = initial.cols();
    size_t peak = 1;
    for (const auto &a : sites)
        peak = std::max({peak, a.down, a.right});
    double loss = 0;
    auto layer = [&](unsigned color, double t) {
        bool v = color >= 2;
        for (unsigned i = 0; i < rows; i++)
            for (unsigned j = 0; j < cols; j++) {
                if ((v ? i : j) % 2 != color % 2 || (v ? i + 1 == rows : j + 1 == cols))
                    continue;
                auto k = i * cols + j;
                loss += gate(sites[k], sites[k + (v ? cols : 1)], v, t, delta, cap, cutoff, peak);
            }
    };
    if (dt != 0)
        for (unsigned k = 0; k < steps; k++) {
            for (unsigned c : {0u, 1u, 2u})
                layer(c, dt / 2);
            layer(3, dt);
            for (unsigned c : {2u, 1u, 0u})
                layer(c, dt / 2);
        }
    return {PEPS(rows, cols, std::move(sites)), loss, peak};
}
} // namespace magicq
