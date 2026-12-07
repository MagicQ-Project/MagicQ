#include <magicq/states.hpp>
#include "core/detail.hpp"
#include "core/views.hpp"
#include <array>
#include <numeric>
#include <random>

namespace magicq {
using namespace detail;

namespace {
// Charge-preserving two-qubit maps have only the 00, single-charge and 11 blocks.
bool charge_blocks(const Amplitudes &u) {
    if (u.size() != 16)
        return false;
    for (unsigned k : {1u, 2u, 3u, 4u, 7u, 8u, 11u, 12u, 13u, 14u})
        if (u[k] != Complex{})
            return false;
    return true;
}
void apply_charge_blocks(Complex *a, std::size_t stride, std::size_t size, std::size_t first,
                         std::size_t second, const Amplitudes &u, bool conjugate) {
    const auto entry = [&](unsigned j) { return conjugate ? std::conj(u[j]) : u[j]; };
    const Complex vacuum = entry(0), both = entry(15);
    const Complex u11 = entry(5), u12 = entry(6), u21 = entry(9), u22 = entry(10);
    const std::size_t lo = std::min(first, second), hi = std::max(first, second);
    for (std::size_t outer = 0; outer < size; outer += 2 * hi)
        for (std::size_t middle = 0; middle < hi; middle += 2 * lo)
            for (std::size_t k = 0; k < lo; ++k) {
                const std::size_t base = (outer + middle + k) * stride;
                auto &one = a[base + first * stride];
                auto &two = a[base + second * stride];
                const Complex v1 = one, v2 = two;
                a[base] *= vacuum;
                one = u11 * v1 + u12 * v2;
                two = u21 * v1 + u22 * v2;
                a[base + (first + second) * stride] *= both;
            }
}

void apply_vector(Complex *start, std::size_t stride, std::size_t d, const std::vector<unsigned> &sites,
                  const Amplitudes &u, bool conjugate = false) {
    if (sites.size() == 2 && charge_blocks(u)) {
        apply_charge_blocks(start, stride, d, std::size_t(1) << sites[0], std::size_t(1) << sites[1], u,
                            conjugate);
        return;
    }
    std::array<std::size_t, 4> offset{};
    const auto local = dim(static_cast<unsigned>(sites.size()));
    for (std::size_t k = 0; k < local; ++k)
        for (std::size_t j = 0; j < sites.size(); ++j)
            offset[k] |= ((k >> j) & 1) << sites[j];
    const auto mask = offset[local - 1];
    for (std::size_t base = 0; base < d; ++base) {
        if (base & mask)
            continue;
        std::array<Complex, 4> v{};
        for (std::size_t k = 0; k < local; ++k)
            v[k] = start[(base | offset[k]) * stride];
        for (std::size_t k = 0; k < local; ++k) {
            Complex sum = 0;
            for (std::size_t j = 0; j < local; ++j) {
                auto a = u[k * local + j];
                sum += (conjugate ? std::conj(a) : a) * v[j];
            }
            start[(base | offset[k]) * stride] = sum;
        }
    }
}
} // namespace
namespace {
template <class Input>
std::vector<std::size_t> draw_basis(const Input &state, std::size_t shots, std::uint64_t seed) {
    std::vector<double> weights(dim(state.qubits()));
    for (std::size_t b = 0; b < weights.size(); ++b)
        weights[b] = std::max(0.0, state.probability(b));
    std::discrete_distribution<std::size_t> distribution(weights.begin(), weights.end());
    std::mt19937_64 rng(seed);
    std::vector<std::size_t> draws(shots);
    for (auto &b : draws)
        b = distribution(rng);
    return draws;
}
} // namespace
std::vector<std::size_t> State::sample_basis(std::size_t shots, std::uint64_t seed) const {
    return draw_basis(*this, shots, seed);
}
std::vector<std::size_t> Density::sample_basis(std::size_t shots, std::uint64_t seed) const {
    return draw_basis(*this, shots, seed);
}
namespace detail {
void validate_kraus(std::size_t d, const std::vector<Amplitudes> &ops) {
    require(!ops.empty(), "channel needs Kraus operators");
    Amplitudes completeness(d * d);
    for (const auto &op : ops) {
        require(op.size() == d * d, "wrong Kraus operator shape");
        finite(op);
        for (std::size_t a = 0; a < d; ++a)
            for (std::size_t b = 0; b < d; ++b)
                for (std::size_t out = 0; out < d; ++out)
                    completeness[a * d + b] += std::conj(op[out * d + a]) * op[out * d + b];
    }
    for (std::size_t a = 0; a < d; ++a)
        for (std::size_t b = 0; b < d; ++b)
            require(std::abs(completeness[a * d + b] - double(a == b)) < 1e-10,
                    "Kraus operators must preserve trace");
}
} // namespace detail
void Density::apply_kraus(const std::vector<unsigned> &sites, const std::vector<Amplitudes> &ops) {
    require(sites.size() == 1 || sites.size() == 2, "dense channels need one or two sites");
    check_sites(n_, sites);
    validate_kraus(dim(static_cast<unsigned>(sites.size())), ops);
    const auto d = dimension();
    Amplitudes result(a_.size());
    for (const auto &op : ops) {
        auto term = a_;
        for (std::size_t col = 0; col < d; ++col)
            apply_vector(term.data() + col, d, d, sites, op);
        for (std::size_t row = 0; row < d; ++row)
            apply_vector(term.data() + row * d, 1, d, sites, op, true);
        for (std::size_t i = 0; i < term.size(); ++i)
            result[i] += term[i];
    }
    a_.swap(result);
}
namespace detail {
void validate_state(const Complex *a, std::size_t size) {
    finite(a, size);
    double norm = 0;
    for (std::size_t k = 0; k < size; ++k)
        norm += std::norm(a[k]);
    require(std::abs(norm - 1) < 1e-9, "state must be normalized");
}
void validate_density(unsigned n, const Complex *a, std::size_t size) {
    auto e = eigen(n, a, size, false);
    double total = std::accumulate(e.values.begin(), e.values.end(), 0.0);
    require(std::abs(total - 1) < 1e-9, "density matrix must have unit trace");
    require(e.values.front() >= -1e-10, "density matrix must be positive semidefinite");
}
StateView borrow_state(const Complex *a, std::size_t size) {
    const unsigned n = logdim(size);
    validate_state(a, size);
    return {a, size, n};
}
DensityView borrow_density(const Complex *a, std::size_t rows, std::size_t cols) {
    require(rows == cols, "Hamiltonian or density matrix has the wrong shape");
    const unsigned n = logdim(rows);
    validate_density(n, a, mul(rows, cols));
    return {a, rows, n};
}
} // namespace detail
State::State(Amplitudes a) : n_(logdim(a.size())), a_(std::move(a)) {
    validate_state(a_.data(), a_.size());
}
State State::basis(unsigned n, std::size_t idx) {
    auto d = dim(n);
    require(idx < d, "basis index out of range");
    Amplitudes a(d);
    a[idx] = 1;
    return State(std::move(a));
}
State State::zero(unsigned n) {
    return basis(n, 0);
}
State State::plus(unsigned n) {
    auto d = dim(n);
    return State(Amplitudes(d, 1 / std::sqrt(double(d))));
}
double State::probability(std::size_t idx) const {
    return std::norm(a_.at(idx));
}
void State::apply(const Gate &g) {
    check_sites(n_, g.sites());
    apply_vector(a_.data(), 1, a_.size(), g.sites(), g.matrix());
}
Density::Density(unsigned n, Amplitudes a) : n_(n), a_(std::move(a)) {}
std::size_t Density::dimension() const {
    return dim(n_);
}
Density Density::from_matrix(unsigned n, Amplitudes a) {
    validate_density(n, a.data(), a.size());
    return {n, std::move(a)};
}
double Density::von_neumann_entropy() const {
    return entropy_bits(eigen(n_, a_, false).values);
}
Density Density::pure(const State &s) {
    const auto &v = s.amplitudes();
    auto d = v.size();
    Amplitudes a(mul(d, d));
    for (std::size_t i = 0; i < d; ++i)
        for (std::size_t j = 0; j < d; ++j)
            a[i * d + j] = v[i] * std::conj(v[j]);
    return {s.qubits(), std::move(a)};
}
Density Density::maximally_mixed(unsigned n) {
    auto d = dim(n);
    Amplitudes a(mul(d, d));
    for (std::size_t i = 0; i < d; ++i)
        a[i * d + i] = 1.0 / d;
    return {n, std::move(a)};
}
Density Density::mixture(const std::vector<double> &weights, const std::vector<State> &ss) {
    require(!ss.empty() && ss.size() == weights.size(), "invalid ensemble size");
    const auto n = ss.front().qubits();
    auto d = dim(n);
    Amplitudes a(mul(d, d));
    double sum = 0;
    for (std::size_t k = 0; k < ss.size(); ++k) {
        detail::probability(weights[k]);
        require(ss[k].qubits() == n, "ensemble sizes differ");
        sum += weights[k];
        const auto &v = ss[k].amplitudes();
        for (std::size_t i = 0; i < d; ++i)
            for (std::size_t j = 0; j < d; ++j)
                a[i * d + j] += weights[k] * v[i] * std::conj(v[j]);
    }
    require(std::abs(sum - 1) < 1e-10, "ensemble weights must sum to one");
    return {n, std::move(a)};
}
double Density::probability(std::size_t idx) const {
    require(idx < dimension(), "basis index out of range");
    return a_[idx * (dimension() + 1)].real();
}
double Density::purity() const {
    double s = 0;
    for (auto x : a_)
        s += std::norm(x);
    return s;
}
Density Density::reduced(const std::vector<unsigned> &keep) const {
    check_sites(n_, keep);
    auto k = static_cast<unsigned>(keep.size());
    auto da = dim(k), d = dimension();
    Amplitudes out(mul(da, da));
    std::size_t mask = 0;
    for (auto q : keep)
        mask |= std::size_t{1} << q;
    std::vector<std::size_t> offsets(da);
    for (std::size_t i = 0; i < da; ++i)
        for (unsigned j = 0; j < k; ++j)
            offsets[i] |= ((i >> j) & 1) << keep[j];
    for (std::size_t e = 0; e < d; ++e)
        if ((e & mask) == 0)
            for (std::size_t i = 0; i < da; ++i)
                for (std::size_t j = 0; j < da; ++j)
                    out[i * da + j] += a_[(e | offsets[i]) * d + (e | offsets[j])];
    return {k, std::move(out)};
}
void Density::apply(const Gate &g) {
    check_sites(n_, g.sites());
    const auto d = dimension();
    for (std::size_t j = 0; j < d; ++j)
        apply_vector(a_.data() + j, d, d, g.sites(), g.matrix());
    for (std::size_t i = 0; i < d; ++i)
        apply_vector(a_.data() + i * d, 1, d, g.sites(), g.matrix(), true);
}
void Density::depolarize(unsigned q, double p) {
    detail::probability(p);
    check_sites(n_, {q});
    auto d = dimension(), bit = dim(q);
    for (std::size_t i = 0; i < d; ++i)
        for (std::size_t j = 0; j < d; ++j) {
            if ((i ^ j) & bit)
                a_[i * d + j] *= 1 - p;
            else if (!(i & bit)) {
                auto &lo = a_[i * d + j];
                auto &hi = a_[(i | bit) * d + (j | bit)];
                auto mean = (lo + hi) * 0.5;
                lo = (1 - p) * lo + p * mean;
                hi = (1 - p) * hi + p * mean;
            }
        }
}
void Density::dephase(unsigned q, double p) {
    detail::probability(p);
    check_sites(n_, {q});
    auto d = dimension(), bit = dim(q);
    for (std::size_t i = 0; i < d; ++i)
        for (std::size_t j = 0; j < d; ++j)
            if ((i ^ j) & bit)
                a_[i * d + j] *= 1 - p;
}
void Density::amplitude_damp(unsigned q, double p) {
    detail::probability(p);
    check_sites(n_, {q});
    auto d = dimension(), bit = dim(q);
    auto root = std::sqrt(1 - p);
    for (std::size_t i = 0; i < d; ++i)
        for (std::size_t j = 0; j < d; ++j) {
            if ((i ^ j) & bit)
                a_[i * d + j] *= root;
            else if (!(i & bit)) {
                auto &hi = a_[(i | bit) * d + (j | bit)];
                a_[i * d + j] += p * hi;
                hi *= 1 - p;
            }
        }
}
} // namespace magicq
