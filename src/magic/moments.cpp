#include "pauli_transform.hpp"
#include "fourth_kernel.hpp"
#include "parallel/workers.hpp"

namespace magicq {
using namespace detail;

namespace {
// Accumulate the two powers together at a single Pauli-weight address.
struct Bin {
    double second = 0;
    double fourth = 0;
};
struct Accum {
    explicit Accum(unsigned n) : weights(n + 1) {}
    std::vector<Bin> weights;
    void add(std::size_t x, std::size_t z, double r) {
        const double v = r * r;
        Bin &bin = weights[pop(x | z)];
        bin.second += v;
        bin.fourth += v * v;
    }
};
Moments finish(std::vector<double> second, std::vector<double> fourth) {
    double p = 0, f = 0;
    for (std::size_t w = 0; w < second.size(); ++w) {
        p += second[w];
        f += fourth[w];
    }
    require(p > 0 && f > 0, "non-positive Pauli moment");
    const double entropy = std::log2(p) - std::log2(f);
    return {p, f, entropy, entropy + 2 * std::log2(p), std::move(fourth), std::move(second)};
}
Moments combine(const std::vector<Accum> &partial, std::size_t d) {
    const auto bins = partial.front().weights.size();
    std::vector<double> second(bins), fourth(bins);
    const double scale = 1. / d;
    for (const auto &t : partial)
        for (std::size_t w = 0; w < bins; ++w) {
            second[w] += t.weights[w].second * scale;
            fourth[w] += t.weights[w].fourth * scale;
        }
    return finish(std::move(second), std::move(fourth));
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
        paired_diagonal(state, x, half);
        // Reuse the scalar fourth-moment register butterflies on the real/imaginary
        // lanes. Unlike its final reduction, the Pauli weight depends on the output
        // index, so retain the natural ordering of the paired block.
        fourth::stages(reinterpret_cast<double *>(half.data()), d, 2, 3);
        const auto low = (x & (~x + 1)) - 1;
        const auto reduced_x = (x >> 1) & ~low;
        for (std::size_t z = 0; z < half.size(); ++z) {
            const double a = 2 * half[z].real(), b = 2 * half[z].imag();
            const double aa = a * a, bb = b * b;
            Bin &bin = out.weights[1 + pop(reduced_x | z)];
            bin.second += aa + bb;
            bin.fourth += aa * aa + bb * bb;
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

Moments terminal_depolarization(const Moments &m, double p) {
    probability(p);
    require(!m.weight_second.empty() && m.weight_second.size() == m.weight_fourth.size(),
            "terminal depolarization needs both weight spectra from dense moments");
    auto second = m.weight_second;
    auto fourth = m.weight_fourth;
    // At weight w the expectation shrinks by (1-p)^w, including the identity at p=1.
    const double decay = (1 - p) * (1 - p);
    double scale = 1;
    for (std::size_t w = 1; w < second.size(); ++w) {
        scale *= decay;
        second[w] *= scale;
        fourth[w] *= scale * scale;
    }
    return finish(std::move(second), std::move(fourth));
}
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
