#include "pauli_transform.hpp"
#include "support_views.hpp"
#include "fourth_kernel.hpp"
#include "parallel/workers.hpp"

namespace magicq {
using namespace detail;

namespace {
// Accumulate the two powers together at a single Pauli-weight address.
using Bin = SupportMoments::Bin;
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
template <bool ExactSupport, class Input>
void moment_range(const Input &state, std::size_t begin, std::size_t end, std::vector<Bin> &out) {
    const auto d = dim(state.qubits());
    if (begin == 0 && end > 0) {
        std::vector<double> probabilities(d);
        for (std::size_t b = 0; b < d; ++b)
            probabilities[b] = state.probability(b);
        fwht(probabilities);
        for (std::size_t z = 0; z < d; ++z) {
            const double v = probabilities[z] * probabilities[z];
            auto &bin = out[ExactSupport ? z : pop(z)];
            bin.second += v;
            bin.fourth += v * v;
        }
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
            // Restore the omitted pivot in z. Its value is immaterial since
            // x contains the pivot, so both Hermitian partners share one support.
            const auto support = x | (z & low) | ((z & ~low) << 1);
            Bin &bin = out[ExactSupport ? support : 1 + pop(reduced_x | z)];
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
        moment_range<false>(s, begin, begin + size + (t < extra), partial[t].weights);
    });
    return combine(partial, d);
}
template <class Input>
SupportMoments by_support(const Input &s, unsigned threads, std::size_t max_elements) {
    const auto d = dim(s.qubits());
    require(d <= max_elements, "subsystem output exceeds max_elements");
    const auto requested = threads ? threads : automatic_threads(d);
    const auto cores = std::max(1u, std::thread::hardware_concurrency());
    const auto count = std::min<std::size_t>({d, max_elements / d, requested, cores});
    std::vector<SupportMoments> partial(count);
    run_workers(count, [&](std::size_t t, const std::atomic<bool> &) {
        const auto size = d / count, extra = d % count, begin = t * size + std::min(t, extra);
        auto &bins = partial[t].bins;
        bins.resize(d);
        moment_range<true>(s, begin, begin + size + (t < extra), bins);
    });
    auto &out = partial.front().bins;
    for (std::size_t t = 1; t < count; ++t)
        for (std::size_t i = 0; i < d; ++i) {
            out[i].second += partial[t].bins[i].second;
            out[i].fourth += partial[t].bins[i].fourth;
        }
    return std::move(partial.front());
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
SupportMoments support_moments(const StateView &s, unsigned threads, std::size_t cap) {
    return by_support(s, threads, cap);
}
SupportMoments support_moments(const DensityView &s, unsigned threads, std::size_t cap) {
    return by_support(s, threads, cap);
}
} // namespace detail

unsigned SupportMoments::qubits() const {
    return logdim(bins.size());
}

namespace {
void check_rates(unsigned n, const std::vector<double> &probabilities) {
    require(probabilities.empty() || probabilities.size() == n,
            "provide one depolarization probability per qubit");
    for (double p : probabilities)
        probability(p);
}

Moments reduced_moments(Bin sum, unsigned count) {
    const double scale = 1. / dim(count);
    const double p = sum.second * scale, f = sum.fourth * scale;
    require(p > 0 && f > 0, "non-positive subsystem moment");
    const double logp = std::log2(p), entropy = logp - std::log2(f);
    return {p, f, entropy, entropy + 2 * logp, {}, {}};
}

struct RegionLevel {
    std::size_t bit;
    double a2, a4;
};

// Descend from the highest selected bit so additions on the way back up
// follow the same balanced order as the full weighted subset transform.
Bin reduce_region(const std::vector<Bin> &bins, const RegionLevel *levels, unsigned count,
                  std::size_t support) {
    if (!count)
        return bins[support];
    const auto &level = levels[count - 1];
    const auto lo = reduce_region(bins, levels, count - 1, support);
    if (level.a2 == 0)
        return lo;
    const auto hi = reduce_region(bins, levels, count - 1, support | level.bit);
    return {lo.second + level.a2 * hi.second, lo.fourth + level.a4 * hi.fourth};
}
} // namespace

Moments SupportMoments::region(std::size_t mask, const std::vector<double> &probabilities) const {
    const auto n = qubits();
    require(mask < bins.size(), "region mask exceeds the number of qubits");
    check_rates(n, probabilities);
    const auto count = pop(mask);
    std::vector<RegionLevel> levels;
    levels.reserve(count);
    for (unsigned q = 0; q < n; ++q) {
        const auto bit = dim(q);
        if (!(mask & bit))
            continue;
        const double a = probabilities.empty() ? 1 : 1 - probabilities[q];
        const double a2 = a * a;
        levels.push_back({bit, a2, a2 * a2});
    }
    return reduced_moments(reduce_region(bins, levels.data(), count, 0), count);
}

std::vector<Moments> SupportMoments::moments(const std::vector<double> &probabilities) const {
    const auto n = qubits();
    check_rates(n, probabilities);
    auto sums = bins;
    // Weighted subset zeta transform. At site q the lower half contains
    // strings with I there. Only the upper half needs the channel factor.
    for (unsigned q = 0; q < n; ++q) {
        const auto step = dim(q);
        const double a = probabilities.empty() ? 1 : 1 - probabilities[q];
        const double a2 = a * a, a4 = a2 * a2;
        for (std::size_t base = 0; base < sums.size(); base += 2 * step)
            for (std::size_t i = base; i < base + step; ++i) {
                auto &hi = sums[i + step];
                hi.second = sums[i].second + a2 * hi.second;
                hi.fourth = sums[i].fourth + a4 * hi.fourth;
            }
    }
    std::vector<Moments> result;
    result.reserve(sums.size());
    for (std::size_t mask = 0; mask < sums.size(); ++mask)
        result.push_back(reduced_moments(sums[mask], pop(mask)));
    return result;
}

SupportMoments support_moments(const State &s, unsigned threads, std::size_t cap) {
    return detail::support_moments(view(s), threads, cap);
}
SupportMoments support_moments(const Density &s, unsigned threads, std::size_t cap) {
    return detail::support_moments(view(s), threads, cap);
}
std::vector<Moments> subsystem_moments(const State &s, unsigned threads, std::size_t cap) {
    return support_moments(s, threads, cap).moments();
}
std::vector<Moments> subsystem_moments(const Density &s, unsigned threads, std::size_t cap) {
    return support_moments(s, threads, cap).moments();
}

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
