// Schmidt truncation and local time evolution follow Vidal, doi:10.1103/PhysRevLett.93.040502.
// For mixed-canonical MPS and its orthogonality center see Schollwöck, doi:10.1016/j.aop.2010.09.012.
#include "chain.hpp"
#include <numeric>
namespace magicq::detail {
std::vector<int> positions(unsigned n, const std::vector<unsigned> &kept) {
    check_sites(n, kept);
    std::vector<int> out(n, -1);
    for (std::size_t i = 0; i < kept.size(); ++i)
        out[kept[i]] = static_cast<int>(i);
    return out;
}

SiteTensor site(std::size_t l, std::size_t p, std::size_t r) {
    return {l, p, r, Amplitudes(mul(mul(l, p), r))};
}
Complex &at(SiteTensor &t, std::size_t l, std::size_t s, std::size_t r) {
    return t.data[(l * t.physical + s) * t.right + r];
}
Complex at(const SiteTensor &t, std::size_t l, std::size_t s, std::size_t r) {
    return t.data[(l * t.physical + s) * t.right + r];
}
Matrix slice(const SiteTensor &t, std::size_t s) {
    Matrix a(t.left, t.right);
    for (std::size_t l = 0; l < t.left; ++l)
        for (std::size_t r = 0; r < t.right; ++r)
            a(l, r) = at(t, l, s, r);
    return a;
}
void validate_chain(const Chain &c, unsigned p) {
    require(!c.empty() && c.front().left == 1 && c.back().right == 1,
            "tensor chain needs open boundaries");
    std::size_t bond = 1;
    for (const auto &t : c) {
        require(t.left == bond && t.physical == p && t.right > 0,
                "incompatible tensor bonds or physical dimension");
        require(t.data.size() == mul(mul(t.left, p), t.right), "wrong tensor buffer size");
        finite(t.data);
        bond = t.right;
    }
}
namespace {
void check_trunc(Truncation t) {
    require(std::isfinite(t.cutoff) && t.cutoff >= 0 && t.cutoff < 1, "cutoff must be in [0,1)");
}
struct Keep {
    std::size_t count;
    double retained;
    double fraction_lost;
};
Keep keep(const std::vector<double> &s, Truncation t, bool density) {
    double total = 0;
    for (auto v : s)
        total += v * v;
    require(total > 0 && std::isfinite(total), "zero or non-finite tensor norm");
    std::size_t k = s.size();
    double dropped = 0;
    while (k > 1) {
        double v = s[k - 1] * s[k - 1];
        if (dropped + v > t.cutoff * total)
            break;
        dropped += v;
        --k;
    }
    if (t.max_bond)
        while (k > t.max_bond) {
            --k;
            dropped += s[k] * s[k];
        }
    if (density && k < s.size() && dropped / total > 1e-24 &&
        std::abs(s[k - 1] - s[k]) <= 1e-11 * s.front())
        throw std::domain_error("MPO truncation would split a degenerate operator-Schmidt multiplet; "
                                "increase the bond cap or tighten the cutoff");
    double retained = 0;
    for (std::size_t j = 0; j < k; ++j)
        retained += s[j] * s[j];
    return {k, retained, dropped / total};
}
Matrix left_matrix(const SiteTensor &a) {
    Matrix m(a.left * a.physical, a.right);
    for (std::size_t l = 0; l < a.left; ++l)
        for (std::size_t s = 0; s < a.physical; ++s)
            for (std::size_t r = 0; r < a.right; ++r)
                m(l + a.left * s, r) = at(a, l, s, r);
    return m;
}
Matrix right_matrix(const SiteTensor &a) {
    Matrix m(a.left, a.physical * a.right);
    for (std::size_t l = 0; l < a.left; ++l)
        for (std::size_t s = 0; s < a.physical; ++s)
            for (std::size_t r = 0; r < a.right; ++r)
                m(l, s + a.physical * r) = at(a, l, s, r);
    return m;
}
SiteTensor from_left(const Matrix &m, std::size_t l, std::size_t p, std::size_t k) {
    auto a = site(l, p, k);
    for (std::size_t i = 0; i < l; ++i)
        for (std::size_t s = 0; s < p; ++s)
            for (std::size_t j = 0; j < k; ++j)
                at(a, i, s, j) = m(i + l * s, j);
    return a;
}
SiteTensor from_right(const Matrix &m, std::size_t k, std::size_t p, std::size_t r) {
    auto a = site(k, p, r);
    for (std::size_t i = 0; i < k; ++i)
        for (std::size_t s = 0; s < p; ++s)
            for (std::size_t j = 0; j < r; ++j)
                at(a, i, s, j) = m(i, s + p * j);
    return a;
}
void move_left(Chain &c, std::size_t i) {
    auto &a = c[i];
    auto [left, iso] = orthogonal_split(right_matrix(a), true);
    auto k = iso.rows;
    auto &prev = c[i - 1];
    auto absorbed = gemm(left_matrix(prev), left);
    prev = from_left(absorbed, prev.left, prev.physical, k);
    a = from_right(iso, k, a.physical, a.right);
}
void move_right(Chain &c, std::size_t i) {
    auto &a = c[i];
    auto [iso, right] = orthogonal_split(left_matrix(a), false);
    auto k = iso.cols;
    auto &next = c[i + 1];
    auto absorbed = gemm(right, right_matrix(next));
    next = from_right(absorbed, k, next.physical, next.right);
    a = from_left(iso, a.left, a.physical, k);
}
Matrix physical_gate(const Amplitudes &u, unsigned arity, bool density, bool reverse) {
    unsigned d = 1u << arity, p = density ? 4 : 2;
    auto dd = arity == 1 ? p : p * p;
    Matrix g(dd, dd);
    auto label = [&](unsigned local, bool bra) {
        unsigned first = local % p, second = local / p;
        if (density) {
            first = bra ? (first >> 1) : (first & 1);
            second = bra ? (second >> 1) : (second & 1);
        }
        return reverse ? (second + 2 * first) : (first + 2 * second);
    };
    for (unsigned s = 0; s < dd; ++s)
        for (unsigned v = 0; v < dd; ++v) {
            g(s, v) = u[label(s, false) * d + label(v, false)];
            if (density)
                g(s, v) *= std::conj(u[label(s, true) * d + label(v, true)]);
        }
    return g;
}
void one_site(SiteTensor &a, const Matrix &g) {
    auto out = site(a.left, a.physical, a.right);
    for (std::size_t l = 0; l < a.left; ++l)
        for (std::size_t s = 0; s < a.physical; ++s)
            for (std::size_t t = 0; t < a.physical; ++t)
                if (g(s, t) != Complex{})
                    for (std::size_t r = 0; r < a.right; ++r)
                        at(out, l, s, r) += g(s, t) * at(a, l, t, r);
    a = std::move(out);
}
void one_qubit(SiteTensor &a, const Amplitudes &u) {
    // The two physical slices are contiguous in the right bond. The old
    // values of both slices fit in registers; the entire tensor stays in place.
    const bool diagonal = u[1] == Complex{} && u[2] == Complex{};
    for (std::size_t l = 0; l < a.left; ++l) {
        auto *up = a.data.data() + l * 2 * a.right;
        auto *down = up + a.right;
        if (diagonal) {
            for (std::size_t r = 0; r < a.right; ++r) {
                up[r] *= u[0];
                down[r] *= u[3];
            }
        } else {
            for (std::size_t r = 0; r < a.right; ++r) {
                auto x = up[r], y = down[r];
                up[r] = u[0] * x + u[1] * y;
                down[r] = u[2] * x + u[3] * y;
            }
        }
    }
}
double two_site(Chain &chain, std::size_t i, const Matrix &gate, Truncation t, bool normalize) {
    auto &a = chain[i];
    auto &b = chain[i + 1];
    auto p = a.physical;
    auto merged = gemm(left_matrix(a), right_matrix(b));
    Matrix out(merged.rows, merged.cols);
    for (std::size_t s = 0; s < p * p; ++s)
        for (std::size_t u = 0; u < p * p; ++u) {
            Complex coeff = gate(s, u);
            if (coeff == Complex{})
                continue;
            for (std::size_t r = 0; r < b.right; ++r)
                for (std::size_t l = 0; l < a.left; ++l)
                    out(l + a.left * (s % p), s / p + p * r) +=
                        coeff * merged(l + a.left * (u % p), u / p + p * r);
        }
    return split_pair(chain, i, std::move(out), t, true, normalize);
}
} // namespace
double split_pair(Chain &chain, std::size_t i, Matrix merged, Truncation t, bool center_right,
                  bool normalize) {
    check_trunc(t);
    auto &a = chain[i];
    auto &b = chain[i + 1];
    auto p = a.physical;
    auto dec = svd(std::move(merged));
    auto chosen = keep(dec.s, t, !normalize);
    auto k = chosen.count;
    double scale = normalize ? 1 / std::sqrt(chosen.retained) : 1;
    for (std::size_t j = 0; j < k; ++j) {
        const double value = dec.s[j] * scale;
        if (center_right) {
            for (std::size_t r = 0; r < dec.vh.cols; ++r)
                dec.vh(j, r) *= value;
        } else {
            for (std::size_t l = 0; l < dec.u.rows; ++l)
                dec.u(l, j) *= value;
        }
    }
    a = from_left(dec.u, a.left, p, k);
    b = from_right(dec.vh, k, p, b.right);
    return chosen.fraction_lost;
}
// A PEPS boundary has nonuniform physical dimensions. Preserve its scale and
// permit cuts inside degenerate multiplets: this is a vector, not a density MPO.
double compress_boundary(Chain &c, std::size_t cap, double cutoff) {
    double loss = 0;
    for (std::size_t i = 0; i + 1 < c.size(); ++i) {
        auto &a = c[i];
        auto &b = c[i+1];
        auto dec = svd(left_matrix(a));
        auto chosen = keep(dec.s, Truncation{cap, cutoff}, false);
        const auto k = chosen.count;
        loss += chosen.fraction_lost;
        Matrix factor(k, a.right);
        for (std::size_t j = 0; j < a.right; ++j)
            for (std::size_t m = 0; m < k; ++m)
                factor(m,j) = dec.s[m] * dec.vh(m,j);
        a = from_left(dec.u, a.left, a.physical, k);
        b = from_right(gemm(factor, right_matrix(b)), k, b.physical, b.right);
    }
    return loss;
}
void right_canonical(Chain &c) {
    for (std::size_t i = c.size() - 1; i > 0; --i)
        move_left(c, i);
}
double normalize_right_log2(Chain &c) {
    // QR/LQ shifts the total norm to the first site. Factor out a positive
    // scale at each step so products of many large or tiny norms stay finite.
    double log_norm = 0;
    for (std::size_t q = c.size(); q-- > 0;) {
        double scale = 0;
        for (auto z : c[q].data)
            scale = std::max(scale, std::abs(z));
        require(scale > 0 && std::isfinite(scale), "zero or non-finite Pauli MPS");
        for (auto &z : c[q].data)
            z /= scale;
        log_norm += std::log2(scale);
        if (q)
            move_left(c, q);
    }
    double squared = 0;
    for (auto z : c.front().data)
        squared += std::norm(z);
    const double norm = std::sqrt(squared);
    for (auto &z : c.front().data)
        z /= norm;
    return 2 * log_norm + std::log2(squared);
}
Chain split_vector(Amplitudes values, unsigned n, unsigned p, Truncation t, bool normalize,
                   double *lost) {
    check_trunc(t);
    require(n > 0, "tensor chains need at least one site");
    Chain c;
    std::size_t left = 1;
    for (unsigned i = 0; i + 1 < n; ++i) {
        Matrix a(left * p, values.size() / (left * p));
        a.data = std::move(values);
        auto dec = svd(std::move(a));
        auto chosen = keep(dec.s, t, !normalize);
        if (lost)
            *lost += chosen.fraction_lost;
        auto k = chosen.count;
        c.push_back(from_left(dec.u, left, p, k));
        values.resize(mul(k, dec.vh.cols));
        double scale = normalize ? 1 / std::sqrt(chosen.retained) : 1;
        for (std::size_t r = 0; r < dec.vh.cols; ++r)
            for (std::size_t j = 0; j < k; ++j)
                values[j + k * r] = scale * dec.s[j] * dec.vh(j, r);
        left = k;
    }
    auto last = site(left, p, 1);
    for (std::size_t l = 0; l < left; ++l)
        for (unsigned s = 0; s < p; ++s)
            at(last, l, s, 0) = values[l + left * s];
    c.push_back(std::move(last));
    return c;
}
EvolutionInfo apply_chain(Chain &c, const Circuit &circ, Truncation t, bool density,
                          std::size_t *known_center) {
    check_trunc(t);
    require(circ.qubits() == c.size(), "circuit/chain size mismatch");
    EvolutionInfo info;
    for (const auto &a : c)
        info.largest_bond = std::max(info.largest_bond, a.right);
    if (circ.gates().empty())
        return info;
    if (!known_center)
        right_canonical(c);
    std::size_t center = known_center ? *known_center : 0;
    const auto swap =
        physical_gate({1, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 1}, 2, density, false);
    auto adjacent = [&](std::size_t i, const Matrix &g) {
        while (center > i + 1) {
            move_left(c, center);
            --center;
        }
        while (center < i) {
            move_right(c, center);
            ++center;
        }
        info.discarded_weight_sum += two_site(c, i, g, t, !density);
        info.largest_bond = std::max(info.largest_bond, c[i].right);
        center = i + 1;
    };
    for (const auto &gate : circ.gates()) {
        if (gate.sites().size() == 1) {
            auto &site = c[gate.sites().front()];
            if (density)
                one_site(site, physical_gate(gate.matrix(), 1, true, false));
            else
                one_qubit(site, gate.matrix());
            continue;
        }
        auto lo = std::min(gate.sites()[0], gate.sites()[1]),
             hi = std::max(gate.sites()[0], gate.sites()[1]);
        for (unsigned j = hi; j > lo + 1; --j)
            adjacent(j - 1, swap);
        adjacent(lo, physical_gate(gate.matrix(), 2, density, gate.sites()[0] > gate.sites()[1]));
        for (unsigned j = lo + 1; j < hi; ++j)
            adjacent(j, swap);
    }
    if (known_center)
        *known_center = center;
    return info;
}
Complex contract_entries(const Chain &c, const std::vector<int> &local) {
    Amplitudes left{1};
    for (std::size_t i = 0; i < c.size(); ++i) {
        const auto &t = c[i];
        Amplitudes next(t.right);
        for (std::size_t l = 0; l < t.left; ++l)
            for (std::size_t r = 0; r < t.right; ++r) {
                auto v = local[i] < 0 ? at(t, l, 0, r) + at(t, l, 3, r)
                                      : at(t, l, static_cast<unsigned>(local[i]), r);
                next[r] += left[l] * v;
            }
        left = std::move(next);
    }
    return left[0];
}
} // namespace magicq::detail

// Schmidt weights in mixed-canonical form, Schollwöck, doi:10.1016/j.aop.2010.09.012.
namespace magicq {
std::vector<double> MPS::schmidt_probabilities(unsigned prefix) const {
    using namespace detail;
    require(prefix <= qubits(), "Schmidt cut lies outside the chain");
    if (!prefix || prefix == qubits())
        return {1.};
    const bool center_on_left = center_ < prefix;
    const std::size_t first = center_on_left ? center_ : prefix;
    const std::size_t last = center_on_left ? prefix - 1 : center_;
    // Both environments outside this window cancel by isometry.
    Chain window(sites_.begin() + first, sites_.begin() + last + 1);
    Matrix matrix;
    if (center_on_left) {
        for (std::size_t i = 0; i + 1 < window.size(); ++i)
            move_right(window, i);
        matrix = left_matrix(window.back());
    } else {
        right_canonical(window);
        matrix = right_matrix(window.front());
    }
    auto weights = svd(std::move(matrix), false).s;
    for (double &s : weights)
        s *= s;
    const double sum = std::accumulate(weights.begin(), weights.end(), 0.);
    for (double &p : weights)
        p /= sum;
    return weights;
}
double MPS::entanglement_entropy(unsigned prefix) const {
    return detail::entropy_bits(schmidt_probabilities(prefix));
}
} // namespace magicq
