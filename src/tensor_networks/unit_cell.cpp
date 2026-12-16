// Double-layer boundary MPS approximation. See Jordan et al., Phys. Rev.
// Lett. 101, 250602 (2008). Here both boundaries approach the probe row
// from a traced exterior, keeping the complete complex layer on the probe.
#include "chain.hpp"
#include <Eigen/Core>
#include <array>
#include <magicq/unit_cell.hpp>
namespace magicq {
namespace {
using namespace detail;
using Mat = Eigen::MatrixXcd;
using Index = std::size_t;
struct Layer {
    Index up, left, down, right;
    Amplitudes v;
    Complex operator()(Index u, Index l, Index d, Index r) const {
        return v[((u * left + l) * down + d) * right + r];
    }
};
Layer layer(const PepsTensor &t, unsigned op = 0) {
    Layer a{t.up * t.up, t.left * t.left, t.down * t.down, t.right * t.right, {}};
    a.v.reserve(a.up * a.left * a.down * a.right);
    for (Index u = 0; u < a.up; u++)
        for (Index l = 0; l < a.left; l++)
            for (Index d = 0; d < a.down; d++)
                for (Index r = 0; r < a.right; r++) {
                    const auto b = t.physical *
                                   (((u / t.up * t.left + l / t.left) * t.down + d / t.down) * t.right +
                                    r / t.right);
                    const auto k = t.physical *
                                   (((u % t.up * t.left + l % t.left) * t.down + d % t.down) * t.right +
                                    r % t.right);
                    if (op == 0) {
                        Complex sum = 0;
                        for (Index s = 0; s < t.physical; ++s)
                            sum += std::conj(t.data[b + s]) * t.data[k + s];
                        a.v.push_back(sum);
                        continue;
                    }
                    const auto b0 = std::conj(t.data[b]), b1 = std::conj(t.data[b + 1]), k0 = t.data[k],
                               k1 = t.data[k + 1];
                    switch (op) {
                    case 1:
                        a.v.push_back(b1 * k0 + b0 * k1);
                        break;
                    case 2:
                        a.v.push_back(Complex(0, 1) * (b1 * k0 - b0 * k1));
                        break;
                    default:
                        a.v.push_back(b0 * k0 - b1 * k1);
                    }
                }
    return a;
}
Index diag_stride(Index doubled) {
    return static_cast<Index>(std::sqrt(double(doubled))) + 1;
}
SiteTensor exterior(Index dim) {
    auto x = site(1, dim, 1);
    for (Index i = 0; i < dim; i += diag_stride(dim))
        x.data[i] = 1.;
    return x;
}
SiteTensor absorb(const SiteTensor &x, const Layer &a, bool reverse, bool first, bool last) {
    auto up = reverse ? a.down : a.up, down = reverse ? a.up : a.down;
    auto L = first ? 1 : a.left, R = last ? 1 : a.right;
    require(x.physical == up, "unit-cell vertical mismatch");
    auto y = site(x.left * L, down, x.right * R);
    for (Index l = 0; l < a.left; l += first ? diag_stride(a.left) : 1)
        for (Index r = 0; r < a.right; r += last ? diag_stride(a.right) : 1)
            for (Index u = 0; u < up; u++)
                for (Index d = 0; d < down; d++) {
                    auto w = reverse ? a(d, l, u, r) : a(u, l, d, r);
                    if (w == Complex{})
                        continue;
                    for (Index i = 0; i < x.left; i++) {
                        auto in = x.data.data() + (i * up + u) * x.right;
                        auto out = y.data.data() +
                                   (((first ? 0 : l) * x.left + i) * down + d) * y.right +
                                   (last ? 0 : r) * x.right;
                        for (Index j = 0; j < x.right; j++)
                            out[j] += w * in[j];
                    }
                }
    return y;
}
// Insert one site of the probe row. Both boundary chains already include bra
// and ket, so the top has an ordinary transpose, with no complex conjugation.
std::vector<Mat> advance_row(const std::vector<Mat> &e, const Layer &a, const SiteTensor &top,
                             const SiteTensor &bottom) {
    std::vector<Mat> next(a.right, Mat::Zero(top.right, bottom.right));
    auto slices = [](const SiteTensor &x) {
        std::vector<Mat> out;
        for (Index i = 0; i < x.physical; i++) {
            Mat m(x.left, x.right);
            for (Index l = 0; l < x.left; l++)
                for (Index r = 0; r < x.right; r++)
                    m(l, r) = at(x, l, i, r);
            out.push_back(std::move(m));
        }
        return out;
    };
    auto upper = slices(top), lower = slices(bottom);
    for (Index l = 0; l < a.left; l++)
        for (Index u = 0; u < a.up; u++) {
            Mat t = upper[u].transpose() * e[l];
            for (Index d = 0; d < a.down; d++) {
                Mat v = t * lower[d];
                for (Index r = 0; r < a.right; r++)
                    next[r] += a(u, l, d, r) * v;
            }
        }
    return next;
}
} // namespace
UnitCellIPEPS::UnitCellIPEPS(unsigned rows, unsigned cols, std::vector<PepsTensor> sites)
    : rows_(rows), cols_(cols), sites_(std::move(sites)) {
    require(rows && cols && mul(rows, cols) == sites_.size(), "one tensor required per unit-cell site");
    Index total = 0;
    for (Index i = 0; i < sites_.size(); i++) {
        auto &t = sites_[i];
        require(t.up && t.left && t.down && t.right && t.physical, "nonempty site tensors required");
        require(t.down == sites_[(i + cols) % sites_.size()].up &&
                    t.right == sites_[i / cols * cols + (i + 1) % cols].left,
                "mismatched periodic unit-cell bond");
        auto n = mul(mul(t.up, t.left), mul(t.down, t.right));
        require(mul(n, t.physical) == t.data.size(), "bad unit-cell tensor size");
        auto size = mul(n, n);
        require(size <= (1u << 20) && total + size <= (1u << 23),
                "unit-cell double-layer workspace exceeded");
        total += size;
        finite(t.data);
        double scale = 0;
        for (auto v : t.data)
            scale = std::max(scale, std::abs(v));
        require(scale > 0 && std::isfinite(scale), "zero or invalid cell tensor");
        for (auto &v : t.data)
            v /= scale;
    }
}
CellObservable UnitCellIPEPS::observe(unsigned row, unsigned col, unsigned chi, unsigned iterations,
                                      double tolerance) const {
    require(row < rows_ && col < cols_, "probe outside unit cell");
    require(sites_[Index(row) * cols_ + col].physical == 2, "Pauli probe requires a qubit site");
    require(chi && iterations && iterations <= 512 && tolerance > 0 && std::isfinite(tolerance),
            "invalid environment settings");
    std::vector<Layer> layers;
    for (auto &t : sites_) {
        auto a = layer(t);
        auto rank = mul(chi, std::max(a.left, a.right));
        auto elements = mul(mul(rank, rank), std::max(a.up, a.down));
        if (elements > (1u << 22) || mul(elements, 2 * iterations + 1) > (1u << 25))
            throw std::length_error("unit-cell boundary workspace exceeded");
        layers.push_back(std::move(a));
    }
    auto &target = sites_[row * cols_ + col];
    const std::array<Layer, 3> op{layer(target, 1), layer(target, 2), layer(target, 3)};
    CellObservable previous;
    unsigned stable = 0;
    for (unsigned radius = 1; radius <= iterations; radius++) {
        CellObservable result;
        result.iterations = radius;
        const Index width = 2 * radius + 1;
        auto index = [&](Index r, Index c) {
            auto y = (row + r + rows_ - radius % rows_) % rows_;
            auto x = (col + c + cols_ - radius % cols_) % cols_;
            return y * cols_ + x;
        };
        auto grow = [&](bool reverse) {
            Chain chain;
            for (Index j = 0; j < width; j++) {
                const auto &a = layers[index(reverse ? width - 1 : 0, j)];
                chain.push_back(exterior(reverse ? a.down : a.up));
            }
            for (Index i = 0; i < radius; i++) {
                for (Index j = 0; j < width; j++)
                    chain[j] = absorb(chain[j], layers[index(reverse ? width - 1 - i : i, j)], reverse,
                                      j == 0, j + 1 == width);
                normalize_right_log2(chain);
                result.discarded_weight_sum += compress_boundary(chain, chi, 0.);
                for (auto &t : chain)
                    result.largest_bond = std::max(result.largest_bond, t.right);
            }
            return chain;
        };
        auto top = grow(false), bottom = grow(true);
        Index left = layers[index(radius, 0)].left;
        std::vector<Mat> prefix(left, Mat::Zero(1, 1));
        for (Index i = 0; i < left; i += diag_stride(left))
            prefix[i](0, 0) = 1;
        auto normalize = [](std::vector<Mat> &v) {
            double n = 0;
            for (auto &m : v)
                n = std::max(n, m.norm());
            require(n > 0 && std::isfinite(n), "invalid row boundary");
            for (auto &m : v)
                m /= n;
        };
        for (Index j = 0; j < radius; j++) {
            prefix = advance_row(prefix, layers[index(radius, j)], top[j], bottom[j]);
            normalize(prefix);
        }
        std::array<std::vector<Mat>, 4> env;
        for (unsigned k = 0; k < 4; k++)
            env[k] = advance_row(prefix, k ? op[k - 1] : layers[index(radius, radius)], top[radius],
                                 bottom[radius]);
        for (Index j = radius + 1; j < width; j++) {
            for (auto &e : env)
                e = advance_row(e, layers[index(radius, j)], top[j], bottom[j]);
            double norm = 0;
            for (auto &m : env[0])
                norm = std::max(norm, m.norm());
            require(norm > 0 && std::isfinite(norm), "invalid row norm");
            for (auto &e : env)
                for (auto &m : e)
                    m /= norm;
        }
        std::array<Complex, 4> values{};
        for (Index k = 0; k < 4; k++)
            for (Index i = 0; i < env[k].size(); i += diag_stride(env[k].size()))
                values[k] += env[k][i](0, 0);
        require(std::abs(values[0]) > 0, "zero patch norm");
        auto mean = [&](Index k) {
            auto x = values[k] / values[0];
            require(std::isfinite(std::abs(x)), "nonfinite cell observable");
            return x;
        };
        auto x = mean(1), y = mean(2), z = mean(3);
        result.x = x.real();
        result.y = y.real();
        result.z = z.real();
        result.residual =
            std::max({std::abs(x - previous.x), std::abs(y - previous.y), std::abs(z - previous.z)});
        const bool physical =
            values[0].real() > 0 && std::abs(values[0].imag()) < 1e-9 * values[0].real() &&
            std::max({std::abs(x.imag()), std::abs(y.imag()), std::abs(z.imag())}) < 1e-9 &&
            std::norm(x) + std::norm(y) + std::norm(z) <= 1 + 1e-9;
        stable = physical && radius > 1 && result.residual < tolerance ? stable + 1 : 0;
        result.converged = stable >= std::max({2u, rows_, cols_});
        if (result.converged)
            return result;
        previous = result;
    }
    return previous;
}
} // namespace magicq
