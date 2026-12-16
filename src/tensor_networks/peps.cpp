// Finite PEPS with exact row-by-row boundary contraction. Verstraete and Cirac,
// arXiv:cond-mat/0407066; boundary contraction as in Jordan et al.,
// doi:10.1103/PhysRevLett.101.250602, here without truncation of the boundary.
#include "chain.hpp"
#include <Eigen/SVD>
#include <array>
#include <functional>
#include <magicq/peps.hpp>
#include <map>

namespace magicq {
using namespace detail;
namespace {
// A contracted local tensor T[u, l, d, r] (C order) of one grid site.
struct Local {
    std::size_t up, left, down, right;
    Amplitudes data;
};
using Dims = std::array<std::size_t, 4>; // up, left, down, right
std::size_t peak_elements(unsigned rows, unsigned cols, const std::function<Dims(unsigned)> &dims) {
    std::size_t peak = 1;
    for (unsigned r = 0; r < rows; ++r)
        for (unsigned c = 0; c < cols; ++c) {
            const auto d = dims(r * cols + c);
            std::size_t prefix = 1, suffix = 1;
            for (unsigned k = 0; k < c; ++k)
                prefix = mul(prefix, dims(r * cols + k)[2]);
            for (unsigned k = c + 1; k < cols; ++k)
                suffix = mul(suffix, dims(r * cols + k)[0]);
            const auto before = mul(mul(mul(prefix, d[1]), d[0]), suffix);
            const auto after = mul(mul(mul(prefix, d[2]), d[3]), suffix);
            const auto local = mul(mul(mul(d[0], d[1]), d[2]), d[3]);
            peak = std::max({peak, before, after, local});
        }
    return peak;
}
// Contract the grid of local tensors. The boundary B has the mixed-radix layout
// [down bonds of sites (r, 0..c-1)] [horizontal bond into (r, c)] [up bonds of (r, c..cols-1)],
// most significant first, so a finished row is already the next row's upper boundary.
Complex contract_rows(unsigned rows, unsigned cols, const std::function<Dims(unsigned)> &dims,
                      const std::function<Local(unsigned)> &make, std::size_t max_elements) {
    const auto peak = peak_elements(rows, cols, dims);
    if (peak > max_elements)
        throw std::length_error("PEPS contraction needs a tensor of " + std::to_string(peak) +
                                " entries, above max_elements = " + std::to_string(max_elements));
    Amplitudes boundary{1};
    for (unsigned r = 0; r < rows; ++r)
        for (unsigned c = 0; c < cols; ++c) {
            const auto t = make(r * cols + c);
            std::size_t prefix = 1, suffix = 1;
            for (unsigned k = 0; k < c; ++k)
                prefix *= dims(r * cols + k)[2];
            for (unsigned k = c + 1; k < cols; ++k)
                suffix *= dims(r * cols + k)[0];
            const auto H = t.left, U = t.up, D = t.down, R = t.right;
            Amplitudes next(prefix * D * R * suffix);
            for (std::size_t p = 0; p < prefix; ++p)
                for (std::size_t h = 0; h < H; ++h)
                    for (std::size_t u = 0; u < U; ++u) {
                        const Complex *source = boundary.data() + ((p * H + h) * U + u) * suffix;
                        for (std::size_t d = 0; d < D; ++d)
                            for (std::size_t q = 0; q < R; ++q) {
                                const Complex weight = t.data[((u * H + h) * D + d) * R + q];
                                if (weight == Complex{})
                                    continue;
                                Complex *target = next.data() + ((p * D + d) * R + q) * suffix;
                                for (std::size_t s = 0; s < suffix; ++s)
                                    target[s] += weight * source[s];
                            }
                    }
            boundary = std::move(next);
        }
    return boundary.at(0);
}
// Compare both separator sizes before allocating any boundary tensors.
// An overflowing direction is harmless if the other direction fits.
using Shapes = std::function<Dims(unsigned)>;
struct Plan {
    unsigned rows, cols;
    bool transpose;
    std::size_t peak;
    unsigned index(unsigned k) const {
        return transpose ? (k % cols) * rows + k / cols : k;
    }
    Dims shape(const Shapes &dims, unsigned k) const {
        const auto d = dims(index(k));
        return transpose ? Dims{d[1], d[0], d[3], d[2]} : d;
    }
};
Plan plan(unsigned rows, unsigned cols, const Shapes &dims) {
    Plan best{rows, cols, false, 0};
    for (bool flip : {false, true}) {
        Plan p{flip ? cols : rows, flip ? rows : cols, flip, 0};
        try {
            p.peak = peak_elements(p.rows, p.cols, [&](unsigned i) { return p.shape(dims, i); });
            if (!best.peak || p.peak < best.peak)
                best = p;
        } catch (const std::length_error &) {
            if (flip && !best.peak)
                throw;
        }
    }
    return best;
}
Local transpose_site(const Local &a) {
    Local b{a.left, a.up, a.right, a.down, Amplitudes(a.data.size())};
    for (std::size_t u = 0; u < a.up; ++u)
        for (std::size_t l = 0; l < a.left; ++l)
            for (std::size_t d = 0; d < a.down; ++d)
                for (std::size_t r = 0; r < a.right; ++r)
                    b.data[((l * a.up + u) * a.right + r) * a.down + d] =
                        a.data[((u * a.left + l) * a.down + d) * a.right + r];
    return b;
}
Complex contract(unsigned rows, unsigned cols, const Shapes &dims,
                 const std::function<Local(unsigned)> &make, std::size_t cap) {
    const auto p = plan(rows, cols, dims);
    if (!p.transpose)
        return contract_rows(rows, cols, dims, make, cap);
    return contract_rows(
        p.rows, p.cols, [&](unsigned k) { return p.shape(dims, k); },
        [&](unsigned k) { return transpose_site(make(p.index(k))); }, cap);
}
std::size_t entry(const PepsTensor &t, std::size_t u, std::size_t l, std::size_t d, std::size_t r,
                  std::size_t s) {
    return (((u * t.left + l) * t.down + d) * t.right + r) * t.physical + s;
}
// sum_{s,s'} conj(A[.., s]) O[s, s'] A[.., s'] with each bond the pair (bra, ket); O = 1 when
// op is null.
Local double_layer(const PepsTensor &a, const Amplitudes *op) {
    Local out{a.up * a.up, a.left * a.left, a.down * a.down, a.right * a.right, {}};
    out.data.assign(mul(mul(mul(out.up, out.left), out.down), out.right), Complex{});
    for (std::size_t ub = 0; ub < a.up; ++ub)
        for (std::size_t lb = 0; lb < a.left; ++lb)
            for (std::size_t db = 0; db < a.down; ++db)
                for (std::size_t rb = 0; rb < a.right; ++rb)
                    for (std::size_t uk = 0; uk < a.up; ++uk)
                        for (std::size_t lk = 0; lk < a.left; ++lk)
                            for (std::size_t dk = 0; dk < a.down; ++dk)
                                for (std::size_t rk = 0; rk < a.right; ++rk) {
                                    Complex sum = 0;
                                    for (unsigned s = 0; s < 2; ++s)
                                        for (unsigned t = 0; t < 2; ++t) {
                                            const Complex o =
                                                op ? (*op)[s * 2 + t] : Complex(s == t ? 1. : 0.);
                                            if (o == Complex{})
                                                continue;
                                            sum += std::conj(a.data[entry(a, ub, lb, db, rb, s)]) * o *
                                                   a.data[entry(a, uk, lk, dk, rk, t)];
                                        }
                                    const auto u = ub * a.up + uk, l = lb * a.left + lk,
                                               d = db * a.down + dk, r = rb * a.right + rk;
                                    out.data[((u * out.left + l) * out.down + d) * out.right + r] = sum;
                                }
    return out;
}
// A Hermitian insertion obeys W[bra,ket] = conj(W[ket,bra]) even for a
// complex PEPS. Rotate each doubled bond into diagonal, symmetric and
// imaginary antisymmetric matrix units. Opposite ends use conjugate unitary
// maps so the network scalar and every cut's Schmidt spectrum are unchanged.
// Swapping bra and ket now conjugates each basis vector, hence every local
// coefficient in this representation is real.
void hermitian_leg(Amplitudes &data, std::size_t dim, std::size_t stride, bool incoming) {
    if (dim == 1)
        return;
    constexpr double half = 0.7071067811865475244;
    const Complex phase(0, incoming ? -half : half);
    for (std::size_t base = 0; base < data.size(); base += dim * dim * stride)
        for (std::size_t i = 0; i < dim; ++i)
            for (std::size_t j = 0; j < i; ++j)
                for (std::size_t k = base; k < base + stride; ++k) {
                    auto &a = data[k + (i * dim + j) * stride];
                    auto &b = data[k + (j * dim + i) * stride];
                    const auto sum = (a + b) * half;
                    b = (a - b) * phase;
                    a = sum;
                }
}
struct Edge {
    std::size_t left = 1, physical = 1, right = 1;
    std::vector<double> data{1.};
    Edge() = default;
    Edge(std::size_t l, std::size_t p, std::size_t r)
        : left(l), physical(p), right(r), data(mul(l, mul(p, r))) {}
    // Both views map the same contiguous right-fastest storage.
    Eigen::Map<Eigen::MatrixXd> rows() {
        return {data.data(), Eigen::Index(physical * right), Eigen::Index(left)};
    }
    Eigen::Map<Eigen::MatrixXd> cols() {
        return {data.data(), Eigen::Index(right), Eigen::Index(physical * left)};
    }
};
using Boundary = std::vector<Edge>;
void canonicalize(Boundary &edge) {
    using Mat = Eigen::MatrixXd;
    Eigen::HouseholderQR<Mat> qr;
    for (std::size_t i = edge.size() - 1; i > 0; --i) {
        auto &a = edge[i];
        auto &prev = edge[i - 1];
        const auto rank = std::min(a.physical * a.right, a.left);
        qr.compute(a.rows());
        Edge reduced(prev.left, prev.physical, rank);
        reduced.cols().noalias() =
            qr.matrixQR().topRows(rank).triangularView<Eigen::Upper>() * prev.cols();
        prev = std::move(reduced);
        a.data.resize(rank * a.physical * a.right);
        a.left = rank;
        a.rows() = qr.householderQ() * Mat::Identity(a.physical * a.right, rank);
    }
}
double compress(Boundary &edge, std::size_t cap, double cutoff) {
    using Mat = Eigen::MatrixXd;
    constexpr int thin = Eigen::ComputeThinU | Eigen::ComputeThinV;
    Eigen::BDCSVD<Mat, thin> large;
    Eigen::JacobiSVD<Mat, Eigen::ColPivHouseholderQRPreconditioner | thin> small;
    double loss = 0;
    for (std::size_t i = 0; i + 1 < edge.size(); ++i) {
        auto &a = edge[i];
        auto &b = edge[i + 1];
        auto apply = [&](auto &solver) {
            solver.compute(a.cols());
            if (solver.info() != Eigen::Success)
                throw std::runtime_error("boundary SVD failed");
            const auto &s = solver.singularValues();
            double total = s.squaredNorm(), drop = 0;
            require(total > 0 && std::isfinite(total), "invalid boundary spectrum");
            std::size_t k = s.size();
            while (k > 1) {
                auto d = s[k - 1] * s[k - 1];
                if (k <= cap && drop + d > cutoff * total)
                    break;
                drop += d;
                --k;
            }
            loss += drop / total;
            Edge next(k, b.physical, b.right);
            next.rows().noalias() = b.rows() * solver.matrixU().leftCols(k);
            next.rows() *= s.head(k).asDiagonal();
            b = std::move(next);
            a.right = k;
            a.data.resize(a.left * a.physical * k);
            a.cols() = solver.matrixV().leftCols(k).transpose();
        };
        if (std::min(a.right, a.physical * a.left) < 12)
            apply(small);
        else
            apply(large);
    }
    return loss;
}
} // namespace

PEPS::PEPS(unsigned rows, unsigned cols, std::vector<PepsTensor> tensors)
    : rows_(rows), cols_(cols), sites_(std::move(tensors)) {
    require(rows > 0 && cols > 0 && mul(rows, cols) <= 4096, "PEPS grid needs 1..4096 sites");
    require(sites_.size() == std::size_t{rows} * cols, "PEPS needs rows * cols site tensors");
    for (unsigned r = 0; r < rows; ++r)
        for (unsigned c = 0; c < cols; ++c) {
            const auto &t = sites_[r * cols + c];
            require(t.physical == 2, "PEPS supports qubit sites only (physical dimension 2)");
            require(t.up > 0 && t.left > 0 && t.down > 0 && t.right > 0, "PEPS bonds must be positive");
            require(r > 0 || t.up == 1, "PEPS bonds leaving the top edge must have dimension 1");
            require(r + 1 < rows || t.down == 1,
                    "PEPS bonds leaving the bottom edge must have dimension 1");
            require(c > 0 || t.left == 1, "PEPS bonds leaving the left edge must have dimension 1");
            require(c + 1 < cols || t.right == 1,
                    "PEPS bonds leaving the right edge must have dimension 1");
            require(r == 0 || t.up == sites_[(r - 1) * cols + c].down, "PEPS vertical bond mismatch");
            require(c == 0 || t.left == sites_[r * cols + c - 1].right,
                    "PEPS horizontal bond mismatch");
            require(t.data.size() == mul(mul(mul(mul(t.up, t.left), t.down), t.right), 2),
                    "wrong PEPS tensor buffer size");
            finite(t.data);
        }
}
PEPS PEPS::product(unsigned rows, unsigned cols, const std::string &bits) {
    require(bits.size() == std::size_t{rows} * cols, "product PEPS needs one bit per site");
    std::vector<PepsTensor> sites;
    for (char b : bits) {
        require(b == '0' || b == '1', "product PEPS expects binary digits");
        PepsTensor t;
        t.data = {0, 0};
        t.data[b - '0'] = 1;
        sites.push_back(std::move(t));
    }
    return PEPS(rows, cols, std::move(sites));
}
std::size_t PEPS::workspace(bool double_layer) const {
    return plan(rows_, cols_,
                [&](unsigned k) {
                    const auto &t = sites_[k];
                    const std::size_t f = double_layer ? 2 : 1;
                    auto p = [f](std::size_t b) { return f == 2 ? mul(b, b) : b; };
                    return Dims{p(t.up), p(t.left), p(t.down), p(t.right)};
                })
        .peak;
}
Complex PEPS::amplitude(const std::string &bits, std::size_t max_elements) const {
    require(bits.size() == qubits(), "amplitude needs one bit per site");
    for (char b : bits)
        require(b == '0' || b == '1', "amplitude expects binary digits");
    auto dims = [&](unsigned k) {
        const auto &t = sites_[k];
        return Dims{t.up, t.left, t.down, t.right};
    };
    auto make = [&](unsigned k) {
        const auto &t = sites_[k];
        Local out{t.up, t.left, t.down, t.right, Amplitudes(t.data.size() / 2)};
        const std::size_t s = bits[k] - '0';
        for (std::size_t j = 0; j < out.data.size(); ++j)
            out.data[j] = t.data[2 * j + s];
        return out;
    };
    return contract(rows_, cols_, dims, make, max_elements);
}
namespace {
Complex sandwich(const PEPS &peps, const std::vector<const Amplitudes *> &ops, std::size_t cap) {
    const auto &sites = peps.tensors();
    auto dims = [&](unsigned k) {
        const auto &t = sites[k];
        return Dims{t.up * t.up, t.left * t.left, t.down * t.down, t.right * t.right};
    };
    auto make = [&](unsigned k) { return double_layer(sites[k], ops[k]); };
    return contract(peps.rows(), peps.cols(), dims, make, cap);
}
} // namespace
double PEPS::norm_squared(std::size_t max_elements) const {
    const auto v = sandwich(*this, std::vector<const Amplitudes *>(qubits(), nullptr), max_elements);
    require(std::isfinite(v.real()) && std::isfinite(v.imag()) && v.real() >= 0 &&
                std::abs(v.imag()) <= 1e-9 * (1 + v.real()),
            "invalid PEPS norm");
    return v.real();
}
Complex PEPS::expectation(const std::vector<unsigned> &sites, const std::vector<Amplitudes> &operators,
                          std::size_t max_elements) const {
    require(sites.size() == operators.size(), "expectation needs one operator per site");
    std::vector<const Amplitudes *> ops(qubits(), nullptr);
    for (std::size_t k = 0; k < sites.size(); ++k) {
        require(sites[k] < qubits(), "expectation site outside the grid");
        require(!ops[sites[k]], "expectation sites must be distinct");
        require(operators[k].size() == 4, "PEPS expectation needs 2 x 2 one-qubit operators");
        finite(operators[k]);
        ops[sites[k]] = &operators[k];
    }
    const double norm = norm_squared(max_elements);
    if (!(norm > 0) || !std::isfinite(norm))
        throw std::domain_error("PEPS norm is zero or not finite");
    return sandwich(*this, ops, max_elements) / norm;
}
double PEPS::pauli_expectation(const std::string &word, std::size_t max_elements) const {
    require(word.size() == qubits(), "Pauli word needs one letter per site");
    static const Amplitudes x{0, 1, 1, 0}, y{0, Complex(0, -1), Complex(0, 1), 0}, z{1, 0, 0, -1};
    std::vector<unsigned> sites;
    std::vector<Amplitudes> ops;
    for (unsigned k = 0; k < word.size(); ++k) {
        switch (word[k]) {
        case 'I':
            continue;
        case 'X':
            ops.push_back(x);
            break;
        case 'Y':
            ops.push_back(y);
            break;
        case 'Z':
            ops.push_back(z);
            break;
        default:
            throw std::invalid_argument("Pauli word expects I, X, Y or Z");
        }
        sites.push_back(k);
    }
    return expectation(sites, ops, max_elements).real();
}
Density PEPS::reduced(const std::vector<unsigned> &keep, std::size_t limit) const {
    require(!keep.empty() && keep.size() <= 4, "exact PEPS reductions require one to four sites");
    check_sites(qubits(), keep);
    const auto n = static_cast<unsigned>(keep.size());
    const auto d = dim(n);
    const double norm = norm_squared(limit);
    require(norm > 0., "zero PEPS norm");
    std::vector<const Amplitudes *> ops(qubits(), nullptr);
    const Amplitudes units[4]{{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 1}};
    Amplitudes rho(d * d);
    // rho[i,j] = < |j><i| >. Contract only the upper triangle.
    for (std::size_t i = 0; i < d; ++i)
        for (std::size_t j = i; j < d; ++j) {
            for (unsigned k = 0; k < n; ++k)
                ops[keep[k]] = &units[2 * ((j >> k) & 1) + ((i >> k) & 1)];
            auto z = sandwich(*this, ops, limit) / norm;
            rho[i * d + j] = z;
            rho[j * d + i] = std::conj(z);
        }
    return Density::from_matrix(n, std::move(rho));
}
// Boundary-MPS contraction, cf. Verstraete & Cirac, cond-mat/0407066.
// Normalize after each row and accumulate the scale separately. No dense
// boundary, dense physical wavefunction or density matrix is formed.
BoundaryEstimate PEPS::boundary_pauli(const std::string &word, std::size_t cap, double cutoff,
                                      std::size_t limit) const {
    require(word.size() == qubits() && word.find_first_not_of("IXYZ") == std::string::npos,
            "expected one I, X, Y or Z per site");
    require(cap && limit && cutoff >= 0 && cutoff < 1, "invalid PEPS compression parameters");
    static const Amplitudes x{0, 1, 1, 0}, y{0, Complex(0, -1), Complex(0, 1), 0}, z{1, 0, 0, -1};
    const bool flip = rows_ < cols_;
    const unsigned width = flip ? rows_ : cols_, height = flip ? cols_ : rows_;
    BoundaryEstimate result{0., 0., 1};
    auto check = [limit](std::size_t size) {
        if (size > limit)
            throw std::length_error("boundary tensor exceeds max_elements");
    };
    // Norm and numerator are identical until the first non-identity row.
    unsigned shared = height;
    for (unsigned k = 0; k < qubits(); ++k)
        if (word[k] != 'I')
            shared = std::min(shared, flip ? k % cols_ : k / cols_);
    Boundary prefix;
    double prefix_log = 0, prefix_loss = 0;
    auto evaluate = [&](bool insert) -> std::pair<Complex, double> {
        Boundary boundary = insert ? std::move(prefix) : Boundary(width);
        double exponent = insert ? prefix_log : 0.;
        if (insert)
            result.discarded_weight_sum += prefix_loss;
        for (unsigned i = insert ? shared : 0; i < height; ++i) {
            if (!insert && i == shared) {
                prefix = boundary;
                prefix_log = exponent;
                prefix_loss = result.discarded_weight_sum;
            }
            for (unsigned j = 0; j < width; ++j) {
                const unsigned k = flip ? j * cols_ + i : i * cols_ + j;
                const auto &t = sites_[k];
                check(mul(t.data.size() / 2, t.data.size() / 2));
                char op = insert ? word[k] : 'I';
                auto w = double_layer(t, op == 'X' ? &x : op == 'Y' ? &y : op == 'Z' ? &z : nullptr);
                hermitian_leg(w.data, t.up, w.left * w.down * w.right, true);
                hermitian_leg(w.data, t.left, w.down * w.right, true);
                hermitian_leg(w.data, t.down, w.right, false);
                hermitian_leg(w.data, t.right, 1, false);
                if (flip)
                    w = transpose_site(w);
                const auto &a = boundary[j];
                auto l = mul(a.left, w.left), r = mul(a.right, w.right);
                check(mul(mul(l, w.down), r));
                Edge b(l, w.down, r);
                for (std::size_t u = 0; u < w.up; ++u)
                    for (std::size_t h = 0; h < w.left; ++h)
                        for (std::size_t d = 0; d < w.down; ++d)
                            for (std::size_t v = 0; v < w.right; ++v) {
                                auto weight =
                                    w.data[((u * w.left + h) * w.down + d) * w.right + v].real();
                                if (weight == 0.)
                                    continue;
                                for (std::size_t m = 0; m < a.left; ++m)
                                    for (std::size_t n = 0; n < a.right; ++n)
                                        b.data[((h * a.left + m) * w.down + d) * r + v * a.right + n] +=
                                            weight * a.data[(m * w.up + u) * a.right + n];
                            }
                boundary[j] = std::move(b);
            }
            canonicalize(boundary);
            double scale = 0;
            for (auto v : boundary.front().data)
                scale = std::hypot(scale, std::abs(v));
            require(std::isfinite(scale), "non-finite PEPS boundary");
            if (scale == 0.)
                return {0., 0.};
            for (auto &v : boundary.front().data)
                v /= scale;
            exponent += std::log(scale);
            if (i + 1 < height) {
                result.discarded_weight_sum += compress(boundary, cap, cutoff);
                for (const auto &a : boundary)
                    result.largest_bond = std::max(result.largest_bond, a.right);
            }
        }
        // The last row has physical dimension one. The right sweep leaves
        // scalar isometries whose complex phases must be retained.
        Complex value = 1.;
        for (const auto &a : boundary)
            value *= a.data.at(0);
        return {value, exponent};
    };
    auto den = evaluate(false);
    require(den.first.real() > 0., "non-positive boundary norm; check the state and increase max_bond");
    if (shared == height) {
        result.value = 1.;
        result.discarded_weight_sum *= 2;
        return result;
    }
    auto num = evaluate(true);
    if (num.first != Complex{})
        result.value = (num.first / den.first) * std::exp(num.second - den.second);
    require(std::isfinite(std::abs(result.value)), "non-finite boundary expectation");
    return result;
}
// Incoming legs are the outgoing bonds of the preceding row and column.
// At each cut store only reachable bra/ket tuples, with equal total charge.
double PEPS::boundary_u1(const std::string &word, const std::vector<std::vector<int>> &down,
                         const std::vector<std::vector<int>> &right, size_t cap) const {
    require(cap && word.size() == qubits() && down.size() == qubits() && right.size() == qubits(),
            "invalid charge grid or boundary budget");
    using Key = std::vector<size_t>;
    using Pair = std::array<Complex, 2>;
    std::map<Key, Pair> edge;
    edge[Key(2 * (size_t(cols_) + 1))] = {1., 1.};
    const std::vector<int> zero{0};
    struct Entry {
        size_t d, r;
        Complex value;
    };
    for (size_t i = 0; i < sites_.size(); i++) {
        const auto &a = sites_[i];
        size_t j = i % cols_;
        require(word[i] == 'I' || word[i] == 'Z', "charge boundary supports I and Z");
        require(down[i].size() == a.down && right[i].size() == a.right, "invalid virtual charges");
        const auto &up = i < cols_ ? zero : down[i - cols_];
        const auto &left = j ? right[i - 1] : zero;
        std::vector<std::array<std::vector<Entry>, 2>> blocks(a.up * a.left);
        bool first = true;
        long long offset = 0;
        for (size_t k = 0; k < a.data.size(); k++) {
            if (a.data[k] == Complex{})
                continue;
            size_t s = k % 2, r = k / 2 % a.right, d = k / 2 / a.right % a.down,
                   in = k / 2 / a.right / a.down;
            long long q = static_cast<long long>(s) + down[i][d] + right[i][r] - up[in / a.left] -
                          left[in % a.left];
            if (first)
                offset = q;
            require(q == offset, "tensor violates U(1) charge rule");
            first = false;
            blocks[in][s].push_back({d, r, a.data[k]});
        }
        std::map<Key, Pair> next;
        for (auto &[key, pair] : edge) {
            const auto &ket = blocks[key[2 * j] * a.left + key[2 * cols_]];
            const auto &bra = blocks[key[2 * j + 1] * a.left + key[2 * cols_ + 1]];
            Key dest = key;
            for (int s = 0; s < 2; s++)
                for (auto &k : ket[s])
                    for (auto &b : bra[s]) {
                        dest[2 * j] = k.d;
                        dest[2 * j + 1] = b.d;
                        dest[2 * cols_] = k.r;
                        dest[2 * cols_ + 1] = b.r;
                        auto &out = next[dest];
                        if (next.size() > cap)
                            throw std::length_error("charge boundary exceeds max_entries");
                        Complex w = k.value * std::conj(b.value);
                        out[0] += pair[0] * w;
                        out[1] += pair[1] * w * (word[i] == 'Z' && s ? -1. : 1.);
                    }
        }
        double scale = 0;
        for (auto &v : next)
            scale = std::max({scale, std::abs(v.second[0]), std::abs(v.second[1])});
        require(scale > 0 && std::isfinite(scale), "invalid charge boundary");
        for (auto &v : next)
            for (auto &x : v.second)
                x /= scale;
        edge.swap(next);
    }
    auto v = edge.begin()->second;
    require(v[0].real() > 0, "invalid charge norm");
    return (v[1] / v[0]).real();
}

State PEPS::state(std::size_t max_elements) const {
    require(qubits() <= 16, "PEPS::state is limited to 16 qubits");
    const auto d = dim(qubits());
    Amplitudes amplitudes(d);
    std::string bits(qubits(), '0');
    for (std::size_t i = 0; i < d; ++i) {
        for (unsigned k = 0; k < qubits(); ++k)
            bits[k] = static_cast<char>('0' + ((i >> k) & 1));
        amplitudes[i] = amplitude(bits, max_elements);
    }
    double norm = 0;
    for (auto a : amplitudes)
        norm += std::norm(a);
    if (!(norm > 0) || !std::isfinite(norm))
        throw std::domain_error("PEPS norm is zero or not finite");
    const double scale = 1 / std::sqrt(norm);
    for (auto &a : amplitudes)
        a *= scale;
    return State(std::move(amplitudes));
}
} // namespace magicq
