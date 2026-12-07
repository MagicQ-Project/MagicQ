#include "chain.hpp"
#include <numeric>

namespace magicq {
using namespace detail;

namespace {
void normalize_trace(Chain &c) {
    auto trace = contract_entries(c, std::vector<int>(c.size(), -1));
    require(std::isfinite(trace.real()) && std::abs(trace.imag()) < 1e-8 && trace.real() > 1e-14,
            "truncation destroyed the MPO trace");
    for (auto &a : c.front().data)
        a /= trace.real();
}
} // namespace

MPO::MPO(Chain c) : MPO(std::move(c), Verified{}) {
    verify_positive();
}
MPO MPO::from_verified_tensors(Chain c) {
    return MPO(std::move(c), Verified{});
}
void MPO::verify_positive() const {
    require(qubits() <= 8,
            "positivity verification for a general MPO requires at most eight sites; use physical MPS "
            "mixtures, increase the bond cap, set the cutoff to zero, or supply externally verified "
            "tensors");
    std::vector<unsigned> all(qubits());
    std::iota(all.begin(), all.end(), 0);
    (void)reduced(all); // Dense Hermiticity, unit trace and positive-semidefinite checks.
}
MPO::MPO(Chain c, Verified) : sites_(std::move(c)) {
    validate_chain(sites_, 4);
    auto tr = contract_entries(sites_, std::vector<int>(qubits(), -1));
    require(std::abs(tr - Complex(1)) < 1e-8, "density MPO must have unit trace");
}
MPO MPO::pure(const MPS &psi) {
    Chain out;
    for (const auto &a : psi.tensors()) {
        auto b = site(mul(a.left, a.left), 4, mul(a.right, a.right));
        for (std::size_t i = 0; i < a.left; ++i)
            for (std::size_t j = 0; j < a.left; ++j)
                for (unsigned s = 0; s < 2; ++s)
                    for (unsigned t = 0; t < 2; ++t)
                        for (std::size_t k = 0; k < a.right; ++k)
                            for (std::size_t l = 0; l < a.right; ++l)
                                at(b, i * a.left + j, s + 2 * t, k * a.right + l) =
                                    at(a, i, s, k) * std::conj(at(a, j, t, l));
        out.push_back(std::move(b));
    }
    return MPO(std::move(out), Verified{});
}
MPO MPO::mixture(const std::vector<double> &weights, const std::vector<MPS> &states) {
    require(!weights.empty() && weights.size() == states.size(), "invalid MPS ensemble");
    const unsigned n = states.front().qubits();
    double total = 0;
    std::vector<MPO> parts;
    std::vector<double> nonzero;
    for (std::size_t k = 0; k < states.size(); ++k) {
        detail::probability(weights[k]);
        total += weights[k];
        require(states[k].qubits() == n, "ensemble sizes differ");
        if (weights[k] > 0) {
            parts.push_back(pure(states[k]));
            nonzero.push_back(weights[k]);
        }
    }
    require(std::abs(total - 1) < 1e-10, "ensemble weights must sum to one");
    Chain result;
    for (unsigned q = 0; q < n; ++q) {
        std::size_t left = 0, right = 0;
        for (const auto &part : parts) {
            left += part.sites_[q].left;
            right += part.sites_[q].right;
        }
        auto combined = site(q ? left : 1, 4, q + 1 < n ? right : 1);
        std::size_t lbase = 0, rbase = 0;
        for (std::size_t k = 0; k < parts.size(); ++k) {
            const auto &t = parts[k].sites_[q];
            double weight = q ? 1 : nonzero[k];
            for (std::size_t l = 0; l < t.left; ++l)
                for (unsigned p = 0; p < 4; ++p)
                    for (std::size_t r = 0; r < t.right; ++r)
                        at(combined, lbase + l, p, rbase + r) += weight * at(t, l, p, r);
            if (q)
                lbase += t.left;
            if (q + 1 < n)
                rbase += t.right;
        }
        result.push_back(std::move(combined));
    }
    return MPO(std::move(result), Verified{});
}
MPO MPO::product(const std::vector<Density> &local) {
    Chain out;
    for (const auto &rho : local) {
        require(rho.qubits() == 1, "MPO product factors must be single-qubit densities");
        auto a = site(1, 4, 1);
        for (unsigned i = 0; i < 2; ++i)
            for (unsigned j = 0; j < 2; ++j)
                a.data[i + 2 * j] = rho.elements()[2 * i + j];
        out.push_back(std::move(a));
    }
    return MPO(std::move(out), Verified{});
}
MPO MPO::from_density(const Density &rho, Truncation t) {
    auto n = rho.qubits();
    auto d = rho.dimension();
    Amplitudes values(mul(d, d));
    for (std::size_t i = 0; i < d; ++i)
        for (std::size_t j = 0; j < d; ++j) {
            std::size_t k = 0;
            for (unsigned q = 0; q < n; ++q)
                k |= (((i >> q) & 1) + 2 * ((j >> q) & 1)) << (2 * q);
            values[k] = rho.elements()[i * d + j];
        }
    double lost = 0;
    auto c = split_vector(std::move(values), n, 4, t, false, &lost);
    normalize_trace(c);
    MPO result(std::move(c), Verified{});
    if (lost > 1e-24)
        result.verify_positive();
    return result;
}
Density MPO::reduced(const std::vector<unsigned> &keep) const {
    auto pos = positions(qubits(), keep);
    auto n = static_cast<unsigned>(keep.size());
    auto d = dim(n);
    Amplitudes a(mul(d, d));
    std::vector<int> local(qubits(), -1);
    for (std::size_t i = 0; i < d; ++i)
        for (std::size_t j = 0; j < d; ++j) {
            for (auto q : keep) {
                unsigned k = pos[q];
                local[q] = ((i >> k) & 1) + 2 * ((j >> k) & 1);
            }
            a[i * d + j] = contract_entries(sites_, local);
        }
    return Density::from_matrix(n, std::move(a));
}
void MPO::depolarize(unsigned q, double p) {
    detail::probability(p);
    require(q < qubits(), "site outside MPO");
    auto &t = sites_[q];
    for (std::size_t l = 0; l < t.left; ++l)
        for (std::size_t r = 0; r < t.right; ++r) {
            auto mean = (at(t, l, 0, r) + at(t, l, 3, r)) * 0.5;
            for (unsigned s = 0; s < 4; ++s)
                at(t, l, s, r) *= 1 - p;
            at(t, l, 0, r) += p * mean;
            at(t, l, 3, r) += p * mean;
        }
}
void MPO::apply_kraus(unsigned q, const std::vector<Amplitudes> &ops) {
    require(q < qubits(), "site outside MPO");
    validate_kraus(2, ops);
    auto &t = sites_[q];
    auto next = site(t.left, 4, t.right);
    for (unsigned i = 0; i < 2; ++i)
        for (unsigned j = 0; j < 2; ++j)
            for (unsigned a = 0; a < 2; ++a)
                for (unsigned b = 0; b < 2; ++b) {
                    Complex weight = 0;
                    for (const auto &op : ops)
                        weight += op[2 * i + a] * std::conj(op[2 * j + b]);
                    if (weight == Complex{})
                        continue;
                    for (std::size_t l = 0; l < t.left; ++l)
                        for (std::size_t r = 0; r < t.right; ++r)
                            at(next, l, i + 2 * j, r) += weight * at(t, l, a + 2 * b, r);
                }
    t = std::move(next);
}
void MPO::dephase(unsigned q, double p) {
    detail::probability(p);
    double a = std::sqrt(1 - p / 2), b = std::sqrt(p / 2);
    apply_kraus(q, {{a, 0, 0, a}, {b, 0, 0, -b}});
}
void MPO::amplitude_damp(unsigned q, double p) {
    detail::probability(p);
    apply_kraus(q, {{1, 0, 0, std::sqrt(1 - p)}, {0, std::sqrt(p), 0, 0}});
}
EvolutionInfo MPO::apply(const Circuit &c, Truncation t) {
    auto staged = sites_;
    auto info = apply_chain(staged, c, t, true);
    normalize_trace(staged);
    MPO result(std::move(staged), Verified{});
    if (info.discarded_weight_sum > 1e-24)
        result.verify_positive();
    sites_.swap(result.sites_);
    return info;
}
} // namespace magicq
