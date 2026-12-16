// Directional corner transfer (Orus & Vidal, Phys. Rev. B 80, 094403).
// Oblique projectors use the reduced, two-site half plane; see also
// Corboz, Rice & Troyer, Phys. Rev. Lett. 113, 046402, supplemental material.
#include "ctm.hpp"
#include "core/detail.hpp"
#include <Eigen/SVD>

namespace magicq::detail {
namespace {
using Mat = Eigen::MatrixXd;
using Edge = std::vector<Mat>;
using Dims = std::array<size_t, 4>;
struct Ring {
    std::array<Mat, 4> corners;
    std::array<Edge, 4> edges;
};
constexpr double invsqrt2 = 0.7071067811865475244;
struct Layer {
    Dims dims;
    std::vector<double> data;
};
Layer layer(const PepsTensor &t) {
    Layer a{{t.up, t.right, t.down, t.left}, {}};
    auto n = t.data.size() / t.physical;
    Amplitudes w(n * n);
    Dims stride{t.left * t.down * t.right, 1, t.right, t.down * t.right};
    for (size_t i = 0; i < n * n; ++i) {
        size_t ket = 0, bra = 0, k = i;
        for (unsigned j = 0; j < 4; j++) {
            auto d = a.dims[j];
            bra += (k % d) * stride[j];
            k /= d;
            ket += (k % d) * stride[j];
            k /= d;
        }
        for (size_t s = 0; s < t.physical; ++s)
            w[i] += t.data[t.physical * ket + s] * std::conj(t.data[t.physical * bra + s]);
    }
    // Hermitian basis on each doubled bond. Opposite legs use conjugate
    // bases, preserving the original bilinear network contraction.
    size_t step = 1;
    for (unsigned axis = 0; axis < 4; axis++) {
        auto d = a.dims[axis];
        Complex phase(0, axis < 2 ? invsqrt2 : -invsqrt2);
        for (size_t base = 0; base < w.size(); base += step * d * d)
            for (size_t i = 0; i < d; i++)
                for (size_t j = i + 1; j < d; j++)
                    for (size_t k = base; k < base + step; k++) {
                        auto &x = w[k + step * (i * d + j)], &y = w[k + step * (j * d + i)];
                        auto sum = invsqrt2 * (x + y);
                        y = phase * (x - y);
                        x = sum;
                    }
        step *= d * d;
    }
    a.data.reserve(w.size());
    for (auto z : w)
        a.data.push_back(z.real());
    for (auto &d : a.dims)
        d *= d;
    return a;
}
void normalize(Mat &m) {
    double z = m.norm();
    require(z > 0 && std::isfinite(z), "singular CTM corner");
    m /= z;
}
struct Enlarged {
    Mat before, after;
    Edge edge;
};
Enlarged absorb(const Ring &s, const Layer &a, unsigned side) {
    // For a left move the clockwise sequence is S,SW,W,NW,N.
    // The new W auxiliary legs are (down,old bottom) and (up,old top).
    unsigned before = (side + 3) % 4, after = (side + 1) % 4, opp = (side + 2) % 4;
    const auto &w = s.edges[side], &south = s.edges[before], &north = s.edges[after];
    Eigen::Index b = w[0].rows(), t = w[0].cols();
    auto rows = south[0].rows(), cols = north[0].cols();
    Enlarged e{Mat(rows, b * south.size()), Mat(t * north.size(), cols), {}};
    for (size_t d = 0; d < south.size(); d++)
        e.before.middleCols(d * b, b).noalias() = south[d] * s.corners[side];
    for (size_t u = 0; u < north.size(); u++)
        e.after.middleRows(u * t, t).noalias() = s.corners[after] * north[u];
    e.edge.resize(a.dims[opp], Mat::Zero(e.before.cols(), e.after.rows()));
    Dims step{1, 0, 0, 0};
    for (int i = 1; i < 4; i++)
        step[i] = step[i - 1] * a.dims[i - 1];
    for (size_t r = 0; r < e.edge.size(); r++)
        for (size_t d = 0; d < south.size(); d++)
            for (size_t u = 0; u < north.size(); u++) {
                auto offset = r * step[opp] + d * step[before] + u * step[after];
                auto block = e.edge[r].block(d * b, u * t, b, t);
                for (size_t l = 0; l < w.size(); l++)
                    block += a.data[offset + l * step[side]] * w[l];
            }
    return e;
}

struct Projectors {
    Mat p, q;
};
Projectors project(const Enlarged &s, const Enlarged &next, unsigned chi) {
    // A and B include the two sites adjacent to the cut. Their shared
    // enlarged index must be truncated in the same basis at both ends.
    Mat a(s.before.rows() * s.edge.size(), s.after.rows());
    Mat b(next.before.cols(), next.after.cols() * next.edge.size());
    for (size_t i = 0; i < s.edge.size(); i++)
        a.middleRows(i * s.before.rows(), s.before.rows()).noalias() = s.before * s.edge[i];
    for (size_t i = 0; i < next.edge.size(); i++)
        b.middleCols(i * next.after.cols(), next.after.cols()).noalias() = next.edge[i] * next.after;
    Mat ab = a * b;
    double scale = ab.norm();
    normalize(ab);
    // Use the unscaled singular values in the inverse square root so QP=I.
    auto finish = [&](const auto &svd) -> Projectors {
        require(svd.info() == Eigen::Success, "CTM projector SVD failed");
        const auto &v = svd.singularValues();
        unsigned k = 1;
        while (k < chi && k < v.size() && v[k] > 1e-12 * v[0])
            ++k;
        Eigen::VectorXd inv = (v.head(k) * scale).array().rsqrt();
        return {(b * svd.matrixV().leftCols(k)) * inv.asDiagonal(),
                inv.asDiagonal() * (svd.matrixU().leftCols(k).adjoint() * a)};
    };
    constexpr int thin = Eigen::ComputeThinU | Eigen::ComputeThinV;
    if (std::min(ab.rows(), ab.cols()) >= 32)
        return finish(Eigen::BDCSVD<Mat, thin>(ab));
    return finish(Eigen::JacobiSVD<Mat, Eigen::ColPivHouseholderQRPreconditioner | thin>(ab));
}
size_t neighbor(size_t i, unsigned side, size_t rows, size_t cols) {
    auto x = i % cols, y = i / cols;
    if (side == 0)
        y = (y + rows - 1) % rows;
    if (side == 1)
        x = (x + 1) % cols;
    if (side == 2)
        y = (y + 1) % rows;
    if (side == 3)
        x = (x + cols - 1) % cols;
    return y * cols + x;
}
void move(std::vector<Ring> &sites, const std::vector<Layer> &layers, size_t rows, size_t cols,
          unsigned side, unsigned chi) {
    auto n = sites.size();
    std::vector<Enlarged> enlarged;
    for (size_t i = 0; i < n; i++)
        enlarged.push_back(absorb(sites[i], layers[i], side));
    std::vector<Projectors> cuts;
    for (size_t i = 0; i < n; i++)
        cuts.push_back(project(enlarged[i], enlarged[neighbor(i, (side + 1) % 4, rows, cols)], chi));
    for (size_t i = 0; i < n; i++) {
        auto &dst = sites[neighbor(i, (side + 2) % 4, rows, cols)];
        auto &e = enlarged[i];
        auto &before = cuts[neighbor(i, (side + 3) % 4, rows, cols)], &after = cuts[i];
        auto &x = dst.corners[side], &y = dst.corners[(side + 1) % 4];
        x = e.before * before.p;
        y = after.q * e.after;
        normalize(x);
        normalize(y);
        auto &edge = dst.edges[side];
        double norm = 0;
        for (size_t j = 0; j < edge.size(); j++) {
            edge[j] = before.q * e.edge[j] * after.p;
            norm += edge[j].squaredNorm();
        }
        require(norm > 0 && std::isfinite(norm), "singular CTM edge");
        for (auto &m : edge)
            m /= std::sqrt(norm);
    }
}
} // namespace

CtmEnv solve_ctm(const UnitCellIPEPS &cell, unsigned chi, unsigned iterations, double tolerance) {
    require(chi && iterations && std::isfinite(tolerance) && tolerance >= 0, "invalid CTM controls");
    CtmEnv env;
    size_t n = cell.tensors().size();
    std::vector<Ring> rings(n);
    std::vector<Layer> layers;
    size_t budget = 1u << 26;
    for (size_t i = 0; i < n; i++) {
        const auto &t = cell.tensors()[i];
        Dims dims{t.up, t.right, t.down, t.left};
        for (unsigned k = 0; k < 4; k++) {
            auto d = dims[k], side = d * d;
            auto span = mul(side, chi);
            require(span <= 4096, "CTM enlarged cut too large");
            auto cost = mul(mul(chi, chi), mul(side, mul(dims[(k + 1) % 4], dims[(k + 1) % 4])));
            cost = mul(cost, mul(dims[(k + 2) % 4], dims[(k + 2) % 4]));
            require(cost <= budget, "CTM workspace exceeded");
            budget -= cost;
            auto &s = rings[i];
            s.corners[k] = Mat::Ones(1, 1);
            for (size_t j = 0; j < side; j++)
                s.edges[k].push_back(Mat::Constant(1, 1, j % (d + 1) == 0 ? 1. : 0.));
        }
        layers.push_back(layer(t));
    }
    std::vector<Eigen::VectorXd> last(4 * n, Eigen::VectorXd::Zero(chi));
    unsigned stable = 0;
    for (unsigned sweep = 0; sweep < iterations; sweep++) {
        for (unsigned k : {3u, 1u, 0u, 2u})
            move(rings, layers, cell.rows(), cell.cols(), k, chi);
        double change = 0;
        for (size_t i = 0; i < 4 * n; i++) {
            Eigen::JacobiSVD<Mat> svd(rings[i / 4].corners[i % 4]);
            require(svd.info() == Eigen::Success, "CTM corner spectrum failed");
            Eigen::VectorXd v = Eigen::VectorXd::Zero(chi);
            v.head(svd.singularValues().size()) = svd.singularValues();
            change = std::max(change, (v - last[i]).norm());
            last[i].swap(v);
        }
        env.iterations = sweep + 1;
        env.residual = change;
        stable = change <= tolerance ? stable + 1 : 0;
        if (stable >= std::max({2u, cell.rows(), cell.cols()})) {
            env.converged = true;
            break;
        }
    }
    // Transform each exposed edge with the transpose of the central
    // tensor's basis change, restoring the ket-major double index.
    env.sites.resize(n);
    for (size_t i = 0; i < n; i++) {
        auto &out = env.sites[i];
        const auto &t = cell.tensors()[i];
        Dims dims{t.up, t.right, t.down, t.left};
        for (unsigned k = 0; k < 4; k++) {
            out.corners[k] = rings[i].corners[k].cast<Complex>();
            size_t d = dims[k];
            auto &edges = out.edges[k];
            for (const auto &m : rings[i].edges[k])
                edges.push_back(m.cast<Complex>());
            Complex phase(0, k < 2 ? invsqrt2 : -invsqrt2);
            for (size_t x = 0; x < d; x++)
                for (size_t y = x + 1; y < d; y++) {
                    auto &a = edges[x * d + y], &b = edges[y * d + x];
                    a *= invsqrt2;
                    b *= phase;
                    auto diff = (a - b).eval();
                    a += b;
                    b.swap(diff);
                }
        }
    }
    return env;
}
} // namespace magicq::detail
