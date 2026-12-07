#include "mpo_contractions.hpp"

namespace magicq {
using namespace detail;

ChargeAsymmetry charge_asymmetry(const Density &rho) {
    const auto d = rho.dimension();
    std::vector<unsigned> charge(d);
    for (std::size_t i = 0; i < d; ++i)
        charge[i] = pop(i);
    long double neutral = 0, off = 0;
    for (std::size_t i = 0; i < d; ++i)
        for (std::size_t j = 0; j < d; ++j) {
            auto &sum = charge[i] == charge[j] ? neutral : off;
            sum += std::norm(rho.elements()[i * d + j]);
        }
    return {double(std::log(neutral + off)), double(std::log(neutral)),
            double(std::log1p(off / neutral))};
}
std::vector<ChargeAsymmetry> MPO::prefix_charge_asymmetry(unsigned count, std::size_t cap) const {
    if (!count)
        count = qubits();
    require(count <= qubits(), "prefix extends past the chain");
    require(cap > 0, "charge-table budget must be positive");
    const auto tail = traced_suffixes(sites_);
    std::vector<Matrix> env(1, Matrix(1, 1));
    env[0](0, 0) = 1.;
    double log_scale = 0.;
    std::vector<ChargeAsymmetry> result;
    result.reserve(count);
    for (std::size_t q = 0; q < count; ++q) {
        const auto &t = sites_[q];
        const std::size_t length = q + 1, sectors = 2 * length + 1;
        if (mul(sectors, mul(t.right, t.right)) > cap)
            throw std::length_error("prefix charge table exceeds max_elements");
        std::vector<Matrix> next(sectors, Matrix(t.right, t.right));
        // env[k] carries charge difference k-q. At the next site the
        // difference changes by ket-bra and the array origin shifts by one.
        for (unsigned s = 0; s < 4; ++s) {
            const unsigned offset = 1 + (s & 1u) - (s >> 1);
            auto a = slice(t, s);
            for (std::size_t k = 0; k < env.size(); ++k) {
                auto term = gemm(a, gemm(env[k], a), true, false);
                auto &dst = next[k + offset].data;
                for (std::size_t i = 0; i < dst.size(); ++i)
                    dst[i] += term.data[i];
            }
        }
        double maximum = 0.;
        for (const auto &m : next)
            for (auto z : m.data)
                maximum = std::max(maximum, std::abs(z));
        require(maximum > 0 && std::isfinite(maximum), "non-finite charge environment");
        log_scale += std::log(maximum);
        double neutral = 0., off = 0.;
        const auto &v = tail[length];
        for (std::size_t k = 0; k < next.size(); ++k) {
            auto &m = next[k];
            for (auto &z : m.data)
                z /= maximum;
            Complex term{};
            double scale = 0.;
            for (std::size_t l = 0; l < t.right; ++l)
                for (std::size_t r = 0; r < t.right; ++r) {
                    const auto x = std::conj(v[l]) * m(l, r) * v[r];
                    term += x;
                    scale += std::abs(x);
                }
            const auto tol = 1e-10 * scale;
            require(std::isfinite(scale) && std::abs(term.imag()) <= tol && term.real() >= -tol,
                    "invalid charge-sector Frobenius norm");
            (k == length ? neutral : off) += std::max(0., term.real());
        }
        require(neutral > 0, "zero neutral-sector weight");
        result.push_back({std::log(neutral + off) + log_scale, std::log(neutral) + log_scale,
                          std::log1p(off / neutral)});
        env = std::move(next);
    }
    return result;
}
} // namespace magicq
