#include "mpo_contractions.hpp"
#include <Eigen/Core>
#include <numeric>

namespace magicq {
using namespace detail;

namespace detail {
// tail[q] is the contraction of the traced suffix starting at site q.
std::vector<Amplitudes> traced_suffixes(const Chain &sites, std::size_t first_needed) {
    std::vector<Amplitudes> tail(sites.size() + 1);
    tail.back() = {1.};
    for (auto q = sites.size(); q-- > first_needed;) {
        const auto &t = sites[q];
        tail[q].resize(t.left);
        for (std::size_t l = 0; l < t.left; ++l)
            for (std::size_t r = 0; r < t.right; ++r)
                tail[q][l] += (at(t, l, 0, r) + at(t, l, 3, r)) * tail[q + 1][r];
    }
    return tail;
}
std::array<Matrix, 4> pauli_transfer(const SiteTensor &a) {
    std::array<Matrix, 4> t = {Matrix(a.left, a.right), Matrix(a.left, a.right),
                               Matrix(a.left, a.right), Matrix(a.left, a.right)};
    for (std::size_t l = 0; l < a.left; ++l)
        for (std::size_t r = 0; r < a.right; ++r) {
            auto v00 = at(a, l, 0, r), v10 = at(a, l, 1, r), v01 = at(a, l, 2, r), v11 = at(a, l, 3, r);
            t[0](l, r) = v00 + v11;
            t[1](l, r) = v01 + v10;
            t[2](l, r) = Complex(0, 1) * (v01 - v10);
            t[3](l, r) = v00 - v11;
        }
    return t;
}
// Integer-replica SRE of pure MPS: Haug and Piroli, doi:10.1103/PhysRevB.107.035148.
// Here the Pauli transfer tensors also accept a density MPO. Apply the Kronecker
// factors one at a time, without allocating the full transfer matrix.
std::size_t power_checked(std::size_t base, unsigned exponent, std::size_t cap) {
    std::size_t out = 1;
    for (unsigned i = 0; i < exponent; ++i) {
        if (base && out > cap / base)
            throw std::length_error("replica workspace exceeds max_elements");
        out *= base;
    }
    return out;
}
template <class Observe>
void walk_replicas(const Chain &c, unsigned copies, std::size_t cap, std::size_t count,
                   Observe &&observe) {
    require(cap > 0, "replica workspace budget must be positive");
    Amplitudes env{1};
    Amplitudes scratch[2];
    double log_scale = 0;
    for (std::size_t q = 0; q < count; ++q) {
        const auto &a = c[q];
        auto l = a.left, r = a.right;
        auto nr = power_checked(r, copies, cap);
        power_checked(l, copies, cap);
        const auto t = pauli_transfer(a);
        Amplitudes accum(nr);
        for (const auto &b : t) {
            const Amplitudes *current = &env;
            const Eigen::Map<const Eigen::MatrixXcd> transfer(b.data.data(), l, r);
            for (unsigned leg = 0; leg < copies; ++leg) {
                // Contract the fastest input leg, and put its output last. After
                // a complete rotation the original replica ordering is restored.
                const auto rest = current->size() / l;
                const auto sz = mul(rest, r);
                if (sz > cap)
                    throw std::length_error("replica intermediate exceeds max_elements");
                const Eigen::Map<const Eigen::MatrixXcd> input(current->data(), l, rest);
                if (leg + 1 == copies) {
                    // Both supported moments have even order, so the final
                    // transfer is conjugated. Accumulate directly in the result.
                    Eigen::Map<Eigen::MatrixXcd> total(accum.data(), rest, r);
                    total.noalias() += .5 * input.transpose() * transfer.conjugate();
                    break;
                }
                auto &next = scratch[leg % 2];
                next.resize(sz);
                Eigen::Map<Eigen::MatrixXcd> output(next.data(), rest, r);
                if (leg % 2)
                    output.noalias() = input.transpose() * transfer.conjugate();
                else
                    output.noalias() = input.transpose() * transfer;
                current = &next;
            }
        }
        double scale = 0;
        for (auto z : accum)
            scale = std::max(scale, std::abs(z));
        require(scale > 0 && std::isfinite(scale), "invalid replica normalization");
        for (auto &z : accum)
            z /= scale;
        log_scale += std::log2(scale);
        env.swap(accum);
        observe(q + 1, env, log_scale);
    }
}
double finish_log(Complex result, double log_scale) {
    require(result.real() > 0 && std::isfinite(result.real()) &&
                std::abs(result.imag()) <= 1e-7 * (1 + result.real()),
            "non-real replica moment");
    return log_scale + std::log2(result.real());
}
double replica_log2(const Chain &c, unsigned copies, std::size_t cap) {
    double result = 0;
    walk_replicas(c, copies, cap, c.size(), [&](auto length, const auto &env, double scale) {
        if (length == c.size())
            result = finish_log(env.front(), scale);
    });
    return result;
}
Moments from_replica_logs(double p, double f, std::size_t sites) {
    const double tol = 1e-8;
    require(p <= tol && p >= -double(sites) - tol && f <= p + tol && f >= -double(sites) - tol,
            "MPO replica moments violate physical purity or fourth-moment bounds");
    return {std::exp2(p), std::exp2(f), p - f, 3 * p - f, {}, {}};
}
} // namespace detail

Moments MPO::replica_moments(std::size_t cap) const {
    require(cap > 0, "replica workspace budget must be positive");
    double p = 0, f = 0;
    if (std::all_of(sites_.begin(), sites_.end(), [](const SiteTensor &a) { return a.right == 1; })) {
        // A bond-one network factorizes exactly, including local complex gauge factors.
        for (const auto &a : sites_) {
            const auto &v = a.data;
            const std::array<Complex, 4> local = {v[0] + v[3], v[1] + v[2],
                                                  Complex(0, 1) * (v[2] - v[1]), v[0] - v[3]};
            double scale = 0;
            for (auto z : local)
                scale = std::max(scale, std::abs(z));
            require(scale > 0 && std::isfinite(scale), "invalid product-MPO normalization");
            double two = 0, four = 0;
            for (auto z : local) {
                auto a2 = std::norm(z / scale);
                two += a2;
                four += a2 * a2;
            }
            const double log_scale = std::log2(scale);
            p += std::log2(.5 * two) + 2 * log_scale;
            f += std::log2(.5 * four) + 4 * log_scale;
        }
    } else {
        p = replica_log2(sites_, 2, cap);
        f = replica_log2(sites_, 4, cap);
    }
    return from_replica_logs(p, f, qubits());
}
std::vector<Moments> MPO::prefix_moments(unsigned count, std::size_t cap) const {
    // Mixed-state witness of Haug and Tarabunga, doi:10.1038/s41534-026-01189-z.
    if (!count)
        count = qubits();
    require(count <= qubits(), "prefix extends past the chain");
    auto tail = traced_suffixes(sites_);
    std::vector<double> purity(count), fourth(count);
    auto sweep = [&](unsigned copies, std::vector<double> &logs) {
        walk_replicas(sites_, copies, cap, count, [&](auto length, const auto &env, double scale) {
            const auto &v = tail[length];
            if (v.size() == 1) {
                logs[length - 1] =
                    finish_log(env.front() * std::pow(std::abs(v.front()), copies), scale);
                return;
            }
            // Each environment leg closes with the same tail, conjugated on
            // alternate copies. Factor contraction avoids materializing v^⊗k.
            auto x = env;
            for (unsigned leg = 0; leg < copies; ++leg) {
                const auto size = x.size() / v.size();
                for (std::size_t j = 0; j < size; ++j) {
                    Complex sum{};
                    for (std::size_t k = 0; k < v.size(); ++k)
                        sum += x[j * v.size() + k] * (leg % 2 ? std::conj(v[k]) : v[k]);
                    x[j] = sum;
                }
                x.resize(size);
            }
            logs[length - 1] = finish_log(x.front(), scale);
        });
    };
    sweep(2, purity);
    sweep(4, fourth);
    std::vector<Moments> out;
    out.reserve(count);
    for (unsigned j = 0; j < count; ++j)
        out.push_back(from_replica_logs(purity[j], fourth[j], j + 1));
    return out;
}
} // namespace magicq
