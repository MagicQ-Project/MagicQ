// Infinite PEPS reduced update, see Phien et al., Phys. Rev. B 92, 035142 (2015).
// Finite PEPS full update, see Lubasch, Cirac and Bañuls, Phys. Rev. B 90, 064425 (2014).
#include "core/detail.hpp"
#include "ctm.hpp"
#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <array>
#include <magicq/full_update.hpp>
#include <numeric>
namespace magicq {
namespace {
using namespace detail;
using Mat = Eigen::MatrixXcd;
using Vec = Eigen::VectorXcd;
struct Axis {
    size_t id, dim;
};
using Axes = std::vector<Axis>;
struct Tensor {
    Axes axes;
    Amplitudes values;
};
size_t checked(size_t a, size_t b, size_t limit) {
    size_t n = mul(a, b);
    if (n > limit)
        throw std::length_error("full update exceeds max_elements per tensor");
    return n;
}
size_t volume(const Axes &axes) {
    size_t n = 1;
    for (auto a : axes)
        n = mul(n, a.dim);
    return n;
}
bool has(const Axes &axes, size_t id) {
    return std::any_of(axes.begin(), axes.end(), [&](Axis a) { return a.id == id; });
}
Axes select(const Axes &a, const Axes &b, bool shared) {
    Axes out;
    for (auto x : a)
        if (has(b, x.id) == shared)
            out.push_back(x);
    return out;
}
Axes join(Axes a, const Axes &b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}
// A fused double leg stores bra*D+ket. Tensor buffers use column-major radix order.
std::vector<size_t> offsets(const Axes &source, const Axes &order) {
    std::vector<size_t> result(1);
    for (auto a : order) {
        size_t stride = 1;
        for (auto x : source) {
            if (x.id == a.id)
                break;
            stride *= x.dim;
        }
        auto n = result.size();
        result.resize(n * a.dim);
        for (size_t j = 1; j < a.dim; j++)
            for (size_t i = 0; i < n; i++)
                result[i + n * j] = result[i] + stride * j;
    }
    return result;
}
Matrix pack(const Tensor &t, const Axes &row, const Axes &col) {
    auto a = offsets(t.axes, row), b = offsets(t.axes, col);
    Matrix m(a.size(), b.size());
    for (size_t j = 0; j < b.size(); j++)
        for (size_t i = 0; i < a.size(); i++)
            m(i, j) = t.values[a[i] + b[j]];
    return m;
}
// Eliminate internal bonds by contracting connected tensors in ascending
// output size, breaking ties by the summed dimension. Disconnected components
// are joined only after all their internal bonds have gone.
Tensor contract(std::vector<Tensor> net, size_t limit) {
    if (net.empty())
        return {{}, {1.}};
    while (net.size() > 1) {
        size_t ia = 0, ib = 1;
        bool connected = false;
        long double best = std::numeric_limits<long double>::infinity();
        for (size_t i = 0; i < net.size(); i++)
            for (size_t j = i + 1; j < net.size(); j++) {
                const auto &a = net[i];
                const auto &b = net[j];
                auto k = volume(select(a.axes, b.axes, true));
                if (connected && k == 1)
                    continue;
                long double cost = (long double)(a.values.size() / k) * (b.values.size() / k);
                if ((!connected && k > 1) || cost < best) {
                    best = cost;
                    ia = i;
                    ib = j;
                    connected = k > 1;
                }
            }
        auto &a = net[ia];
        auto &b = net[ib];
        auto left = select(a.axes, b.axes, false), right = select(b.axes, a.axes, false),
             mid = select(a.axes, b.axes, true);
        checked(volume(left), volume(right), limit);
        auto c = gemm(pack(a, left, mid), pack(b, mid, right));
        double scale = 0;
        for (auto z : c.data)
            scale = std::max(scale, std::abs(z));
        require(scale > 0 && std::isfinite(scale), "singular PEPS environment");
        for (auto &z : c.data)
            z /= scale;
        a = {join(left, right), std::move(c.data)};
        net.erase(net.begin() + ib);
    }
    return std::move(net.front());
}
struct Layout {
    size_t bond, outer, stride, physical;
    size_t index(size_t i, size_t k, size_t s) const {
        return ((i / stride * bond + k) * stride + i % stride) * physical + s;
    }
    Mat read(const PepsTensor &a) const {
        Mat m(outer * physical, bond);
        for (size_t i = 0; i < outer; i++)
            for (size_t k = 0; k < bond; k++)
                for (size_t s = 0; s < physical; s++)
                    m(physical * i + s, k) = a.data[index(i, k, s)];
        return m;
    }
    void write(PepsTensor &a, const Mat &m) {
        bond = m.cols();
        a.data.resize(m.size());
        for (size_t i = 0; i < outer; i++)
            for (size_t k = 0; k < bond; k++)
                for (size_t s = 0; s < physical; s++)
                    a.data[index(i, k, s)] = m(physical * i + s, k);
    }
};
// Enumerate bra/ket offsets for a local tensor in (up,left,down,right) order.
std::vector<size_t> fused(const Axes &legs) {
    size_t n = volume(legs);
    std::vector<size_t> indices(n * n);
    for (size_t i = 0; i < n; i++)
        for (size_t j = 0; j < n; j++) {
            size_t b = i, k = j, h = 0;
            for (auto it = legs.rbegin(); it != legs.rend(); ++it) {
                auto d = it->dim;
                h = h * d * d + b % d * d + k % d;
                b /= d;
                k /= d;
            }
            indices[i * n + j] = h;
        }
    return indices;
}
// Trace each external bond with a bra-ket delta.
using Patch = std::vector<const PepsTensor *>;
Mat metric(const Patch &patch, size_t cols, size_t x, size_t y, size_t limit) {
    std::vector<Tensor> net;
    // Bound the initial double layer as a whole, including trace vectors.
    size_t remaining = limit;
    auto reserve = [&](size_t n) {
        if (n > remaining)
            throw std::length_error("full update network exceeds max_elements");
        remaining -= n;
    };
    Axes exterior;
    const size_t shared = 2 * x + (y != x + 1 || cols == 1);
    size_t open = 2 * patch.size();
    for (size_t i = 0; i < patch.size(); ++i) {
        const auto &a = *patch[i];
        Axes legs;
        auto leg = [&](size_t d, size_t id, bool outside) {
            if (d == 1)
                return;
            if (outside) {
                id = open++;
                auto dim = checked(d, d, limit);
                reserve(dim);
                Tensor line{{{id, dim}}, Amplitudes(dim)};
                for (size_t j = 0; j < d; j++)
                    line.values[j * d + j] = 1;
                net.push_back(std::move(line));
            }
            legs.push_back({id, d});
        };
        leg(a.up, 2 * (i - cols) + 1, i < cols);
        leg(a.left, 2 * (i - 1), i % cols == 0);
        leg(a.down, 2 * i + 1, i + cols >= patch.size());
        leg(a.right, 2 * i, i % cols == cols - 1);
        if (i == x || i == y) {
            for (auto v : legs)
                if (v.id != shared)
                    exterior.push_back(v);
            continue;
        }
        size_t n = volume(legs);
        if (n == 1) {
            double w = 0;
            for (auto z : a.data)
                w += std::norm(z);
            require(w > 0 && std::isfinite(w), "invalid scalar environment");
            continue; // positive common scale cancels from relative errors
        }
        reserve(checked(n, n, limit));
        Tensor t{legs, Amplitudes(n * n)};
        auto idx = fused(legs);
        for (auto &v : t.axes)
            v.dim *= v.dim;
        for (size_t b = 0; b < n; b++)
            for (size_t k = 0; k < n; k++)
                for (size_t s = 0; s < a.physical; s++)
                    t.values[idx[b * n + k]] +=
                        std::conj(a.data[a.physical * b + s]) * a.data[a.physical * k + s];
        net.push_back(std::move(t));
    }
    size_t n = volume(exterior);
    checked(n, n, limit);
    auto env = contract(std::move(net), limit);
    auto idx = fused(exterior);
    for (auto &v : exterior)
        v.dim *= v.dim;
    auto off = offsets(env.axes, exterior);
    require(off.size() == env.values.size(), "environment shape mismatch");
    Mat e(n, n);
    for (size_t i = 0; i < n; i++)
        for (size_t j = 0; j < n; j++)
            e(i, j) = env.values[off[idx[i * n + j]]];
    e = (.5 * (e + e.adjoint())).eval();
    double scale = e.norm();
    require(scale > 0 && std::isfinite(scale), "empty environment");
    return e / scale;
}
// Stack the external indices as rows, retaining all physical channels.
Mat channels(const Mat &pair, size_t p, size_t q) {
    size_t l = pair.rows() / p, r = pair.cols() / q;
    Mat out(l * r, p * q);
    for (size_t i = 0; i < l; i++)
        for (size_t j = 0; j < r; j++)
            for (size_t s = 0; s < p; s++)
                for (size_t t = 0; t < q; t++)
                    out(i * r + j, q * s + t) = pair(p * i + s, q * j + t);
    return out;
}
Mat solve_side(const Mat &fixed, const Mat &e, const Mat &target, bool left, size_t p, size_t q,
               size_t limit) {
    size_t physical = left ? p : q, fixed_dim = left ? q : p;
    size_t rank = fixed.cols(), other = fixed.rows() / fixed_dim, n = e.rows(), free = n / other,
           cols = mul(free, rank);
    checked(cols, cols, limit);
    checked(n, cols, limit);
    checked(cols, physical, limit);
    Mat normal = Mat::Zero(cols, cols), rhs = Mat::Zero(cols, physical);
    for (size_t t = 0; t < fixed_dim; t++) {
        Mat design = Mat::Zero(n, cols);
        for (size_t i = 0; i < free; i++)
            for (size_t j = 0; j < other; j++)
                for (size_t k = 0; k < rank; k++)
                    design(left ? i * other + j : j * free + i, i * rank + k) =
                        fixed(fixed_dim * j + t, k);
        Mat weighted = design.adjoint() * e;
        normal.noalias() += weighted * design;
        for (size_t s = 0; s < physical; s++)
            rhs.col(s).noalias() += weighted * target.col(left ? q * s + t : q * t + s);
    }
    normal.diagonal().array() += 1e-12 * normal.norm();
    Eigen::LDLT<Mat> solver(normal);
    require(solver.info() == Eigen::Success, "singular ALS system");
    Mat solution = solver.solve(rhs);
    require(solution.allFinite(), "nonfinite ALS update");
    Mat out(physical * free, rank);
    for (size_t i = 0; i < free; i++)
        for (size_t s = 0; s < physical; s++)
            for (size_t k = 0; k < rank; k++)
                out(physical * i + s, k) = solution(i * rank + k, s);
    return out;
}
// Reduced full update: the gate acts only on the physical and shared legs.
// QR absorbs the remaining isometry into the double-layer environment.
Mat reduce(Mat &factor, size_t physical) {
    size_t n = factor.rows() / physical, d = factor.cols();
    Matrix m(n, physical * d);
    for (size_t i = 0; i < n; i++)
        for (size_t s = 0; s < physical; s++)
            for (size_t k = 0; k < d; k++)
                m(i, physical * k + s) = factor(physical * i + s, k);
    auto [q, r] = orthogonal_split(m, false);
    factor.resize(physical * r.rows, d);
    for (size_t i = 0; i < r.rows; i++)
        for (size_t s = 0; s < physical; s++)
            for (size_t k = 0; k < d; k++)
                factor(physical * i + s, k) = r(i, physical * k + s);
    return Eigen::Map<const Mat>(q.data.data(), q.rows, q.cols);
}
Mat restore(const Mat &q, const Mat &factor, size_t physical) {
    Mat out(physical * q.rows(), factor.cols());
    for (size_t s = 0; s < physical; s++) {
        Mat x(q.cols(), factor.cols());
        for (Eigen::Index i = 0; i < x.rows(); i++)
            x.row(i) = factor.row(physical * i + s);
        Mat y = q * x;
        for (Eigen::Index i = 0; i < y.rows(); i++)
            out.row(physical * i + s) = y.row(i);
    }
    return out;
}
// Follow three consecutive edges around one end of the two-site hole.
// The two cuts separating the halves retain their full CTM dimensions.
Mat half_ring(const CtmSite &env, const PepsTensor &a, const Mat &q, unsigned shared, size_t limit,
              bool transpose) {
    const unsigned u = (shared + 1) % 4, v = (shared + 2) % 4, w = (shared + 3) % 4;
    const std::array<size_t, 4> dim{a.up, a.right, a.down, a.left};
    std::array<size_t, 4> strides{};
    size_t n = 1;
    for (unsigned d : {1u, 2u, 3u, 0u})
        if (d != shared) {
            strides[d] = n;
            n = mul(n, dim[d]);
        }
    const auto &x = env.edges[u], &y = env.edges[v], &z = env.edges[w];
    require(x.size() == dim[u] * dim[u] && y.size() == dim[v] * dim[v] && z.size() == dim[w] * dim[w] &&
                n == size_t(q.rows()),
            "CTM hole dimension mismatch");
    size_t m = q.cols(), width = checked(x.front().rows(), z.front().cols(), limit);
    checked(width, mul(m, m), limit);
    checked(width, mul(n, n), limit);
    // Contract the three exterior legs in their original tensor storage order.
    Mat ring(width, n * n);
    std::vector<Mat> tail;
    for (const auto &t : z)
        tail.emplace_back(env.corners[w] * t);
    for (size_t i = 0; i < x.size(); i++) {
        Mat head = x[i] * env.corners[v];
        for (size_t j = 0; j < y.size(); j++) {
            Mat middle = head * y[j];
            for (size_t k = 0; k < z.size(); k++) {
                const size_t ket =
                    i / dim[u] * strides[u] + j / dim[v] * strides[v] + k / dim[w] * strides[w];
                const size_t bra =
                    i % dim[u] * strides[u] + j % dim[v] * strides[v] + k % dim[w] * strides[w];
                Mat piece = middle * tail[k];
                if (transpose)
                    piece.transposeInPlace();
                ring.col(bra * n + ket) = Eigen::Map<Vec>(piece.data(), width);
            }
        }
    }
    Mat out(width, m * m);
    // Two GEMMs per retained bra instead of a dense Kronecker projection.
    Mat tmp(width * n, m);
    tmp.noalias() = Eigen::Map<const Mat>(ring.data(), width * n, n) * q.conjugate();
    for (size_t i = 0; i < m; i++)
        out.middleCols(i * m, m).noalias() = Eigen::Map<const Mat>(tmp.col(i).data(), width, n) * q;
    return out;
}
Mat pair_metric(const CtmSite &a, const CtmSite &b, const PepsTensor &x, const PepsTensor &y,
                const Mat &q, const Mat &r, bool vertical, size_t limit, double &correction) {
    unsigned direction = vertical ? 2 : 1;
    auto l = half_ring(a, x, q, direction, limit, false);
    auto h = half_ring(b, y, r, (direction + 2) % 4, limit, true);
    require(l.rows() == h.rows(), "CTM halves are incompatible");
    Mat joined = l.transpose() * h;
    size_t n = q.cols() * r.cols(), m = r.cols();
    Mat raw(n, n);
    for (size_t i = 0; i < n; i++)
        for (size_t j = 0; j < n; j++)
            raw(i, j) = joined((i / m) * q.cols() + j / m, (i % m) * m + j % m);
    // Arbitrary scalar gauges of corners cancel after trace normalization.
    auto scale = raw.trace();
    require(std::abs(scale) > 0 && raw.allFinite(), "invalid CTM exterior");
    raw /= scale;
    Mat hermitian = (raw + raw.adjoint()) * .5;
    Eigen::SelfAdjointEigenSolver<Mat> solver(hermitian);
    require(solver.info() == Eigen::Success, "CTM metric diagonalization failed");
    Mat psd = solver.eigenvectors() * solver.eigenvalues().cwiseMax(0.).asDiagonal() *
              solver.eigenvectors().adjoint();
    correction = (psd - raw).norm() / raw.norm();
    require(std::isfinite(correction), "nonfinite CTM metric correction");
    return psd;
}
struct Result {
    double seed, best;
    unsigned it;
    bool done;
    double correction;
};
void validate_options(double dt, size_t cap, double delta, unsigned sweeps, double tol, size_t limit) {
    require(std::isfinite(dt) && std::isfinite(delta) && std::isfinite(dt * delta) && cap && sweeps &&
                tol > 0 && std::isfinite(tol) && limit,
            "invalid full update options");
}
struct Exterior {
    const Patch *patch = nullptr;
    size_t cols = 0, first = 0, second = 0;
    const CtmSite *left = nullptr, *right = nullptr;
    Exterior(const Patch &p, size_t w, size_t i, size_t j) : patch(&p), cols(w), first(i), second(j) {}
    Exterior(const CtmSite &a, const CtmSite &b) : left(&a), right(&b) {}
};
Result optimize(PepsTensor &a, PepsTensor &b, bool vertical, double dt, size_t cap, double delta,
                unsigned sweeps, double tol, size_t limit, const Exterior &env,
                const Amplitudes *gate = nullptr) {
    validate_options(dt, cap, delta, sweeps, tol, limit);
    auto &da = vertical ? a.down : a.right;
    auto &db = vertical ? b.up : b.left;
    const size_t p = a.physical, ph = b.physical;
    require(gate || (p == 2 && ph == 2), "XXZ requires two qubits");
    Layout x{da, a.data.size() / p / da, vertical ? a.right : 1, p},
        y{db, b.data.size() / ph / db, vertical ? b.left * b.down * b.right : b.down * b.right, ph};
    double correction = 0.;
    auto orig_x = x, orig_y = y;
    Mat q, rq;
    checked(a.data.size(), 1, limit);
    checked(b.data.size(), 1, limit);
    Mat fa = x.read(a), fb = y.read(b);
    if (env.left) {
        q = reduce(fa, p);
        rq = reduce(fb, ph);
        x.outer = q.cols();
        y.outer = rq.cols();
    }
    auto n = checked(x.outer, y.outer, limit);
    checked(n, n, limit);
    const size_t channels_count = mul(p, ph);
    checked(n, channels_count, limit);
    Mat pair = fa * fb.transpose();
    if (gate) {
        // Each row contains physical amplitudes at a fixed pair of exterior indices.
        // Mapping a row-major gate as column-major transposes it for right multiplication.
        const Eigen::Map<const Mat> transpose(gate->data(), channels_count, channels_count);
        Mat flattened = channels(pair, p, ph) * transpose;
        for (size_t i = 0; i < x.outer; i++)
            for (size_t j = 0; j < y.outer; j++)
                for (size_t u = 0; u < p; u++)
                    for (size_t v = 0; v < ph; v++)
                        pair(i * p + u, j * ph + v) = flattened(i * y.outer + j, u * ph + v);
        double weight = pair.squaredNorm();
        require(weight > 0 && std::isfinite(weight), "invalid gate output");
    } else {
        auto par = std::polar(1., -dt * delta / 4), stay = std::conj(par) * std::cos(dt / 2),
             swap = std::conj(par) * Complex(0, -std::sin(dt / 2));
        for (size_t i = 0; i < x.outer; i++)
            for (size_t j = 0; j < y.outer; j++) {
                auto t = pair(2 * i, 2 * j + 1), u = pair(2 * i + 1, 2 * j);
                pair(2 * i, 2 * j) *= par;
                pair(2 * i + 1, 2 * j + 1) *= par;
                pair(2 * i, 2 * j + 1) = stay * t + swap * u;
                pair(2 * i + 1, 2 * j) = stay * u + swap * t;
            }
    }
    Matrix m(pair.rows(), pair.cols());
    std::copy_n(pair.data(), pair.size(), m.data.begin());
    auto dec = svd(std::move(m));
    size_t rank = std::min(cap, dec.s.size());
    while (rank > 1 && dec.s[rank - 1] <= 1e-14 * dec.s[0])
        --rank;
    Mat l(p * x.outer, rank), r(ph * y.outer, rank);
    for (size_t k = 0; k < rank; k++) {
        double scale = std::sqrt(dec.s[k]);
        for (size_t i = 0; i < p * x.outer; i++)
            l(i, k) = scale * dec.u(i, k);
        for (size_t i = 0; i < ph * y.outer; i++)
            r(i, k) = scale * dec.vh(k, i);
    }
    Mat e = env.left ? pair_metric(*env.left, *env.right, a, b, q, rq, vertical, limit, correction)
                     : metric(*env.patch, env.cols, env.first, env.second, limit);
    auto target = channels(pair, p, ph);
    auto squared = [&](const Mat &v) { return (v.adjoint() * e * v).trace().real(); };
    double norm = squared(target);
    require(norm > 0 && std::isfinite(norm), "zero or nonfinite target norm");
    auto error = [&](const Mat &left, const Mat &right) {
        double v = squared(channels(left * right.transpose(), p, ph) - target) / norm;
        require(v >= -1e-10 && std::isfinite(v), "invalid full update norm");
        return std::sqrt(std::max(0., v));
    };
    double seed = error(l, r), best = seed;
    unsigned it = 0;
    bool done = best <= tol;
    while (it < sweeps && !done) {
        auto u = solve_side(r, e, target, true, p, ph, limit);
        auto v = solve_side(u, e, target, false, p, ph, limit);
        double next = error(u, v);
        ++it;
        if (next > best) {
            done = next - best <= tol;
            break;
        }
        done = next <= tol || best - next <= tol;
        best = next;
        l = std::move(u);
        r = std::move(v);
    }
    if (env.left) {
        l = restore(q, l, p);
        r = restore(rq, r, ph);
        // A rank-deficient step must not permanently reduce the iPEPS bond cap.
        if (rank < cap) {
            l.conservativeResize(Eigen::NoChange, cap);
            r.conservativeResize(Eigen::NoChange, cap);
            l.rightCols(cap - rank).setZero();
            r.rightCols(cap - rank).setZero();
            rank = cap;
        }
    }
    orig_x.write(a, l);
    orig_y.write(b, r);
    da = db = rank;
    return {seed, best, it, done, correction};
}
} // namespace
FullUpdateResult full_update(const PEPS &initial, unsigned first, unsigned second, double dt,
                             size_t cap, double delta, unsigned sweeps, double tol, size_t limit) {
    if (first > second)
        std::swap(first, second);
    require(second < initial.qubits() &&
                (second - first == initial.cols() ||
                 (second - first == 1 && first / initial.cols() == second / initial.cols())),
            "full update requires adjacent sites");
    auto sites = initial.tensors();
    Patch patch;
    for (auto &t : initial.tensors())
        patch.push_back(&t);
    auto out = optimize(sites[first], sites[second], second - first == initial.cols(), dt, cap, delta,
                        sweeps, tol, limit, {patch, initial.cols(), first, second});
    return {PEPS(initial.rows(), initial.cols(), std::move(sites)), out.seed, out.best, out.it,
            out.done};
}
CellUpdateResult full_update_cell(const UnitCellIPEPS &initial, unsigned first, unsigned second,
                                  double dt, unsigned padding, double delta, unsigned sweeps,
                                  double tol, size_t limit) {
    size_t rows = initial.rows(), cols = initial.cols();
    require(padding > 0 && padding <= 8, "padding must be 1..8");
    require(first != second && first < initial.tensors().size() && second < initial.tensors().size(),
            "the two cell sites must be distinct");
    size_t r = first / cols, c = first % cols;
    bool vertical = ((r + 1) % rows) * cols + c == second;
    require(vertical || r * cols + (c + 1) % cols == second,
            "second must be the right or down neighbour of first");
    size_t h = 2 * padding + 1 + vertical, w = 2 * padding + 2 - vertical;
    Patch patch;
    for (size_t i = 0; i < h; i++)
        for (size_t j = 0; j < w; j++) {
            size_t y = (r + i + rows - padding % rows) % rows,
                   x = (c + j + cols - padding % cols) % cols;
            patch.push_back(&initial.tensors()[y * cols + x]);
        }
    auto sites = initial.tensors();
    auto cap = vertical ? sites[first].down : sites[first].right;
    size_t i = padding * w + padding;
    auto out = optimize(sites[first], sites[second], vertical, dt, cap, delta, sweeps, tol, limit,
                        {patch, w, i, i + (vertical ? w : 1)});
    return {UnitCellIPEPS(rows, cols, std::move(sites)), out.seed, out.best, out.it, out.done};
}
static InfiniteUpdateResult update_infinite_impl(const UnitCellIPEPS &initial, unsigned first,
                                                 unsigned second, double dt, unsigned chi,
                                                 unsigned iterations, double ctm_tolerance,
                                                 double delta, unsigned sweeps, double tol,
                                                 size_t limit, const Amplitudes *gate) {
    auto rows = initial.rows(), cols = initial.cols();
    require(first != second && first < initial.tensors().size() && second < initial.tensors().size(),
            "the two cell sites must be distinct");
    size_t i = first / cols, j = first % cols;
    bool vertical = ((i + 1) % rows) * cols + j == second;
    require(vertical || i * cols + (j + 1) % cols == second,
            "second must be the right or down neighbour of first");
    const auto p = initial.tensors()[first].physical, q = initial.tensors()[second].physical;
    if (gate) {
        auto dim = mul(p, q);
        require(gate->size() == checked(dim, dim, limit), "gate dimension mismatch");
        finite(*gate);
    } else
        require(p == 2 && q == 2, "XXZ requires two qubits");
    auto sites = initial.tensors();
    auto cap = vertical ? sites[first].down : sites[first].right;
    validate_options(dt, cap, delta, sweeps, tol, limit);
    auto env = solve_ctm(initial, chi, iterations, ctm_tolerance);
    auto out = optimize(sites[first], sites[second], vertical, dt, cap, delta, sweeps, tol, limit,
                        {env.sites[first], env.sites[second]}, gate);
    return {UnitCellIPEPS(rows, cols, std::move(sites)),
            out.seed,
            out.best,
            out.it,
            out.done,
            env.converged,
            env.residual,
            env.iterations,
            out.correction};
}
InfiniteUpdateResult full_update_infinite(const UnitCellIPEPS &initial, unsigned first, unsigned second,
                                          double dt, unsigned chi, unsigned iterations,
                                          double ctm_tolerance, double delta, unsigned sweeps,
                                          double tol, size_t limit) {
    return update_infinite_impl(initial, first, second, dt, chi, iterations, ctm_tolerance, delta,
                                sweeps, tol, limit, nullptr);
}
InfiniteUpdateResult full_update_gate(const UnitCellIPEPS &initial, unsigned first, unsigned second,
                                      const Amplitudes &gate, unsigned chi, unsigned iterations,
                                      double ctm_tolerance, unsigned sweeps, double tol, size_t limit) {
    return update_infinite_impl(initial, first, second, 0., chi, iterations, ctm_tolerance, 1., sweeps,
                                tol, limit, &gate);
}
} // namespace magicq
