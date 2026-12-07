#include "chain.hpp"
#include <array>

namespace magicq {
using namespace detail;

MPS::MPS(Chain tensors) : sites_(std::move(tensors)) {
    validate_chain(sites_, 2);
    right_canonical(sites_);
    double norm = 0;
    for (auto v : sites_[0].data)
        norm += std::norm(v);
    require(std::abs(norm - 1) < 1e-9, "MPS must be normalized");
}
MPS MPS::product(const std::string &bits) {
    require(!bits.empty(), "product state needs a site");
    Chain c;
    for (char b : bits) {
        require(b == '0' || b == '1', "product state expects binary digits");
        auto t = site(1, 2, 1);
        t.data[b - '0'] = 1;
        c.push_back(std::move(t));
    }
    return MPS(std::move(c));
}
MPS MPS::from_state(const State &s, Truncation t) {
    return MPS(split_vector(s.amplitudes(), s.qubits(), 2, t, true));
}
State MPS::state() const {
    auto d = dim(qubits());
    Amplitudes current{1};
    std::size_t prefixes = 1;
    for (const auto &a : sites_) {
        Amplitudes next(mul(prefixes * 2, a.right));
        for (std::size_t p = 0; p < prefixes; ++p)
            for (unsigned s = 0; s < 2; ++s)
                for (std::size_t l = 0; l < a.left; ++l)
                    for (std::size_t r = 0; r < a.right; ++r)
                        next[(p + prefixes * s) * a.right + r] +=
                            current[p * a.left + l] * at(a, l, s, r);
        prefixes *= 2;
        current.swap(next);
    }
    require(current.size() == d, "MPS expansion size mismatch");
    return State(std::move(current));
}
Density MPS::reduced(const std::vector<unsigned> &keep) const {
    auto pos = positions(qubits(), keep);
    const auto n = static_cast<unsigned>(keep.size());
    auto d = dim(n);
    bool prefix = true;
    for (unsigned i = 0; i < n; ++i)
        prefix = prefix && keep[i] == i;
    if (prefix) {
        // Mixed-canonical form (Schollwöck, doi:10.1016/j.aop.2010.09.012):
        // sites strictly beyond the center cancel against their adjoints.
        if (n == 0)
            return Density(0, {1.});
        Matrix a(1, 1);
        a(0, 0) = 1.;
        for (unsigned q = 0; q < n; ++q) {
            const auto &t = sites_[q];
            Matrix next(2 * a.rows, t.right);
            for (unsigned s = 0; s < 2; ++s) {
                const auto block = gemm(a, slice(t, s));
                for (std::size_t j = 0; j < t.right; ++j)
                    std::copy_n(block.data.begin() + j * a.rows, a.rows,
                                next.data.begin() + j * next.rows + s * a.rows);
            }
            a = std::move(next);
        }
        Matrix gram;
        if (center_ < n) {
            gram = gemm(a, a, false, true);
        } else {
            auto rank = sites_[center_].right;
            Matrix env(rank, rank);
            for (std::size_t i = 0; i < rank; ++i)
                env(i, i) = 1.;
            for (auto next = center_ + 1; next > n; --next) {
                const auto &t = sites_[next - 1];
                Matrix left(t.left, t.left);
                for (unsigned s = 0; s < 2; ++s) {
                    auto block = slice(t, s);
                    auto term = gemm(gemm(block, env), block, false, true);
                    for (std::size_t k = 0; k < left.data.size(); ++k)
                        left.data[k] += term.data[k];
                }
                env = std::move(left);
            }
            gram = gemm(gemm(a, env), a, false, true);
        }
        for (auto &z : gram.data)
            z = std::conj(z); // Hermiticity converts it to row-major
        return Density(n, std::move(gram.data));
    }
    Amplitudes rho(mul(d, d));
    std::vector<std::array<Matrix, 2>> matrices;
    for (const auto &t : sites_)
        matrices.push_back({slice(t, 0), slice(t, 1)});
    for (std::size_t i = 0; i < d; ++i)
        for (std::size_t j = 0; j <= i; ++j) {
            Matrix env(1, 1);
            env(0, 0) = 1;
            for (std::size_t q = 0; q < sites_.size(); ++q) {
                const auto &a = matrices[q];
                int k = pos[q];
                if (k < 0) {
                    auto e0 = gemm(a[0], gemm(env, a[0]), true), e1 = gemm(a[1], gemm(env, a[1]), true);
                    for (std::size_t b = 0; b < e0.data.size(); ++b)
                        e0.data[b] += e1.data[b];
                    env = std::move(e0);
                } else
                    env = gemm(a[(j >> k) & 1], gemm(env, a[(i >> k) & 1]), true);
            }
            rho[i * d + j] = env(0, 0);
            rho[j * d + i] = std::conj(env(0, 0));
        }
    return Density::from_matrix(n, std::move(rho));
}
EvolutionInfo MPS::apply(const Circuit &c, Truncation trunc) {
    auto staged = sites_;
    auto center = center_;
    auto info = apply_chain(staged, c, trunc, false, &center);
    sites_.swap(staged);
    center_ = center;
    return info;
}
// Conditional Pauli sampling for MPS: Lami and Collura, doi:10.1103/PhysRevLett.131.180401.
} // namespace magicq
