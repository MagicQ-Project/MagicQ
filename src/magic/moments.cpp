#include "pauli_transform.hpp"
#include "parallel/workers.hpp"

namespace magicq {
using namespace detail;

namespace {
struct Accum {
    explicit Accum(unsigned n) : weights(n + 1) {}
    double second = 0;
    std::vector<double> weights;
    void add(std::size_t x, std::size_t z, double r) {
        const double v = r * r;
        second += v;
        weights[pop(x | z)] += v * v;
    }
};
Moments combine(const std::vector<Accum> &partial, std::size_t d) {
    auto weights = partial.front().weights;
    std::fill(weights.begin(), weights.end(), 0);
    double second = 0, fourth = 0;
    for (const auto &t : partial) {
        second += t.second;
        for (std::size_t w = 0; w < weights.size(); ++w)
            weights[w] += t.weights[w];
    }
    for (auto &value : weights) {
        value /= d;
        fourth += value;
    }
    const double purity = second / d;
    require(purity > 0 && fourth > 0, "non-positive Pauli moment");
    const double entropy = std::log2(purity) - std::log2(fourth);
    return {purity, fourth, entropy, entropy + 2 * std::log2(purity), std::move(weights)};
}
template <class Input>
void moment_range(const Input &state, std::size_t begin, std::size_t end, Accum &out) {
    const auto d = dim(state.qubits());
    if (begin == 0 && end > 0) {
        std::vector<double> probabilities(d);
        for (std::size_t b = 0; b < d; ++b)
            probabilities[b] = state.probability(b);
        fwht(probabilities);
        for (std::size_t z = 0; z < d; ++z)
            out.add(0, z, probabilities[z]);
        ++begin;
    }
    Amplitudes half(d / 2);
    for (std::size_t x = begin; x < end; ++x) {
        paired_block(state, x, half);
        const auto low = (x & (~x + 1)) - 1;
        const auto reduced_x = (x >> 1) & ~low;
        for (std::size_t z = 0; z < half.size(); ++z) {
            const double a = 2 * half[z].real(), b = 2 * half[z].imag();
            const double aa = a * a, bb = b * b;
            out.second += aa + bb;
            out.weights[1 + pop(reduced_x | z)] += aa * aa + bb * bb;
        }
    }
}
template <class Input> Moments fast(const Input &s, unsigned threads) {
    const auto d = dim(s.qubits());
    if (!threads)
        threads = automatic_threads(d);
    auto count = std::min<std::size_t>(threads, d);
    std::vector<Accum> partial(count, Accum(s.qubits()));
    run_workers(count, [&](std::size_t t, const std::atomic<bool> &) {
        const auto size = d / count, extra = d % count, begin = t * size + std::min(t, extra);
        moment_range(s, begin, begin + size + (t < extra), partial[t]);
    });
    return combine(partial, d);
}
template <class Input> Moments reference(const Input &s) {
    std::vector<Accum> partial(1, Accum(s.qubits()));
    const auto d = dim(s.qubits());
    for (std::size_t x = 0; x < d; ++x)
        for (std::size_t z = 0; z < d; ++z)
            partial[0].add(x, z, expect(s, x, z));
    return combine(partial, d);
}
} // namespace

namespace detail {
Moments moments(const StateView &s, unsigned t) {
    return fast(s, t);
}
Moments moments(const DensityView &s, unsigned t) {
    return fast(s, t);
}
} // namespace detail

Moments moments(const State &s, unsigned t) {
    return detail::moments(view(s), t);
}
Moments moments(const Density &s, unsigned t) {
    return detail::moments(view(s), t);
}
Moments reference_moments(const State &s) {
    return reference(s);
}
Moments reference_moments(const Density &s) {
    return reference(s);
}
} // namespace magicq
