#include "mpo_contractions.hpp"
#include <numeric>
#include <random>

namespace magicq {
using namespace detail;

namespace {
std::array<Matrix, 4> pauli_step(const Matrix &env, const Matrix &A, const Matrix &B) {
    const auto ea = gemm(env, A), eb = gemm(env, B);
    const auto aa = gemm(A, ea, true), bb = gemm(B, eb, true), ab = gemm(A, eb, true);
    const auto d = A.cols;
    std::array<Matrix, 4> out = {Matrix(d, d), Matrix(d, d), Matrix(d, d), Matrix(d, d)};
    for (std::size_t i = 0; i < d; ++i)
        for (std::size_t j = 0; j < d; ++j) {
            const auto ba = std::conj(ab(j, i));
            out[0](i, j) = aa(i, j) + bb(i, j);
            out[1](i, j) = ab(i, j) + ba;
            out[2](i, j) = Complex(0, 1) * (ba - ab(i, j));
            out[3](i, j) = aa(i, j) - bb(i, j);
        }
    return out;
}
class PauliSampler {
  public:
    PauliSampler(Chain canonical, std::uint64_t seed) : rng_(seed) {
        right_canonical(canonical);
        matrices_.reserve(canonical.size());
        for (const auto &t : canonical)
            matrices_.push_back({slice(t, 0), slice(t, 1)});
    }
    double draw(std::string *word = nullptr, bool *identity = nullptr) {
        if (identity)
            *identity = true;
        Matrix env(1, 1);
        env(0, 0) = 1;
        double log_squared = 0;
        if (word) {
            word->clear();
            word->reserve(matrices_.size());
        }
        for (const auto &a : matrices_) {
            auto branches = pauli_step(env, a[0], a[1]);
            std::array<double, 4> norm{};
            for (unsigned j = 0; j < 4; ++j)
                norm[j] = frob(branches[j]);
            const double sum = std::accumulate(norm.begin(), norm.end(), 0.);
            require(sum > 0 && std::isfinite(sum), "invalid Pauli sampling weights");
            const double draw = std::generate_canonical<double, 53>(rng_) * sum;
            double running = 0;
            unsigned chosen = 0;
            for (unsigned j = 0; j < 4; ++j) {
                if (norm[j] > 0)
                    chosen = j;
                running += norm[j];
                if (running > draw)
                    break;
            }
            if (identity && chosen)
                *identity = false;
            if (word)
                word->push_back("IXYZ"[chosen]);
            log_squared += std::log(norm[chosen]);
            env = std::move(branches[chosen]);
            const double scale = 1 / std::sqrt(norm[chosen]);
            for (auto &z : env.data)
                z *= scale;
        }
        return log_squared;
    }

  private:
    std::vector<std::array<Matrix, 2>> matrices_;
    std::mt19937_64 rng_;
};
struct Running {
    std::size_t count = 0;
    double mean = 0, squares = 0;
    void add(double v) {
        ++count;
        double delta = v - mean;
        mean += delta / count;
        squares += delta * (v - mean);
    }
    double error() const {
        return std::sqrt(std::max(0.0, squares) / (double(count) * (count - 1)));
    }
};
std::size_t bell_index(char p) {
    switch (p) {
    case 'X':
        return 1;
    case 'Z':
        return 2;
    case 'Y':
        return 3;
    default:
        return 0;
    }
}
} // namespace

std::vector<PauliSample> MPS::sample_paulis(std::size_t count, std::uint64_t seed) const {
    require(count > 0, "at least one Pauli sample is required");
    PauliSampler sampler(sites_, seed);
    std::vector<PauliSample> result(count);
    for (auto &sample : result)
        sample.log_squared_expectation = sampler.draw(&sample.word);
    return result;
}
Estimate MPS::sample_sre1(std::size_t count, std::uint64_t seed) const {
    require(count >= 2, "standard errors require at least two samples");
    PauliSampler sampler(sites_, seed);
    Running r;
    for (std::size_t i = 0; i < count; ++i)
        r.add(-sampler.draw() / std::log(2.0));
    return {r.mean, r.error(), count};
}
Sre2Estimate MPS::sample_sre2(std::size_t count, std::uint64_t seed) const {
    require(count >= 2, "standard errors require at least two samples");
    PauliSampler sampler(sites_, seed);
    const double log_two = std::log(2.0), log_identity = -double(qubits()) * log_two;
    const double log_other = std::log1p(-std::exp(log_identity));
    Running r;
    double top = -std::numeric_limits<double>::infinity();
    while (r.count < count) {
        bool identity;
        const double score = sampler.draw(nullptr, &identity);
        if (identity)
            continue; // Its exact contribution is known even when 2^-n is tiny.
        if (score > top) {
            const double scale = std::exp(top - score);
            r.mean *= scale;
            r.squares *= scale * scale;
            top = score;
        }
        r.add(std::exp(score - top));
    }
    auto log_moment = [&](double log_conditional) {
        const double b = log_other + log_conditional, max = std::max(log_identity, b);
        return max + std::log(std::exp(log_identity - max) + std::exp(b - max));
    };
    const double mean_log = top + std::log(r.mean), log_F = log_moment(mean_log);
    const double standard_error = std::exp(log_other + top - log_F) * r.error() / log_two;
    // Conditional squared Pauli expectations are in [0,1]. Hoeffding's inequality
    // gives a conservative finite-sample interval even when rare Paulis go unobserved.
    const double mean = std::min(1., std::exp(mean_log)),
                 eps = std::sqrt(std::log(40.) / (2 * double(count)));
    const double hi = std::min(1., mean + eps), lo = std::max(0., mean - eps);
    return {{-log_F / log_two, standard_error, count},
            -log_moment(std::log(hi)) / log_two,
            -log_moment(lo > 0 ? std::log(lo) : -std::numeric_limits<double>::infinity()) / log_two};
}
// Bell magic of pure states: Haug and Kim, doi:10.1103/PRXQuantum.4.010301.
Estimate MPS::bell_magic(std::size_t count, std::uint64_t seed) const {
    require(count >= 2, "standard errors require at least two samples");
    PauliSampler sampler(sites_, seed);
    Running r;
    std::array<std::string, 4> words;
    for (std::size_t t = 0; t < count; ++t) {
        for (auto &word : words)
            sampler.draw(&word);
        unsigned parity = 0;
        for (unsigned q = 0; q < qubits(); ++q) {
            auto a = bell_index(words[0][q]) ^ bell_index(words[1][q]);
            auto b = bell_index(words[2][q]) ^ bell_index(words[3][q]);
            parity ^= ((a & 1) * (b >> 1)) ^ ((a >> 1) * (b & 1));
        }
        r.add(2.0 * parity);
    }
    return {r.mean, r.error(), count};
}

SampledWitness MPO::sample_witness2(std::size_t samples, std::uint64_t seed, unsigned prefix) const {
    // Pauli-coordinate MPS: Tarabunga et al., doi:10.1103/PhysRevLett.133.010601.
    // Sequential Born sampling: Ferris and Vidal, doi:10.1103/PhysRevB.85.165146.
    // Mixed witness: Haug and Tarabunga, doi:10.1038/s41534-026-01189-z.
    require(samples >= 2, "witness standard errors require at least two samples");
    const unsigned length = prefix ? prefix : qubits();
    require(length <= qubits(), "sampled prefix extends past the chain");
    Chain paulis;
    paulis.reserve(length);
    // Trace the suffix just once. The last transfer is a column even when
    // the cut passes through a large entangled bond.
    const auto tail = length < qubits() ? traced_suffixes(sites_, length)[length] : Amplitudes{1.};
    for (unsigned q = 0; q < length; ++q) {
        const auto &t = sites_[q];
        auto transfer = pauli_transfer(t);
        const bool last = q + 1 == length;
        auto local = site(t.left, 4, last ? 1 : t.right);
        for (std::size_t i = 0; i < t.left; ++i)
            for (unsigned s = 0; s < 4; ++s)
                for (std::size_t j = 0; j < t.right; ++j) {
                    if (last)
                        at(local, i, s, 0) += transfer[s](i, j) * tail[j];
                    else
                        at(local, i, s, j) = transfer[s](i, j);
                }
        paulis.push_back(std::move(local));
    }
    // Z = sum_P |tr(rho P)|^2 = 2^length tr(rho^2). Canonicalization
    // puts the conditional probabilities in the squared norms of the branches.
    const double mass = normalize_right_log2(paulis);
    const double tol = 1e-10 * (1 + length);
    require(mass >= -tol && mass <= length + tol, "invalid normalization of the Pauli distribution");
    const double log_z = std::clamp(mass, 0., double(length));
    const double log_purity = log_z - length;
    std::mt19937_64 rng(seed);
    Running estimate;
    double top = -std::numeric_limits<double>::infinity();
    Amplitudes left, branches;
    for (std::size_t sample = 0; sample < samples; ++sample) {
        left.assign(1, 1.);
        double log_square = log_z;
        for (const auto &t : paulis) {
            const auto step = 4 * t.right;
            branches.assign(step, 0.);
            for (std::size_t i = 0; i < t.left; ++i)
                for (std::size_t j = 0; j < step; ++j)
                    branches[j] += left[i] * t.data[i * step + j];
            std::array<double, 4> weights{};
            for (unsigned s = 0; s < 4; ++s)
                for (std::size_t j = 0; j < t.right; ++j)
                    weights[s] += std::norm(branches[s * t.right + j]);
            double total = std::accumulate(weights.begin(), weights.end(), 0.);
            require(total > 0 && std::isfinite(total), "invalid conditional Pauli weights");
            const double draw = std::ldexp(double(rng() >> 11), -53) * total;
            double cumulative = 0;
            unsigned choice = 0;
            for (unsigned s = 0; s < 4; ++s) {
                if (weights[s] > 0)
                    choice = s;
                cumulative += weights[s];
                if (cumulative > draw)
                    break;
            }
            log_square += std::log2(weights[choice] / total);
            const double norm = std::sqrt(weights[choice]);
            left.resize(t.right);
            for (std::size_t j = 0; j < t.right; ++j)
                left[j] = branches[choice * t.right + j] / norm;
        }
        require(log_square <= tol, "sampled Pauli expectation exceeds unity");
        log_square = std::min(0., log_square);
        if (log_square > top) {
            const double rescale = std::exp2(top - log_square);
            estimate.mean *= rescale;
            estimate.squares *= rescale * rescale;
            top = log_square;
        }
        estimate.add(std::exp2(log_square - top));
    }
    // The unlogged mean estimates F / purity. The known identity contribution
    // gives 1/Z <= E[Y] <= 1. These bounds hold even if a rare word was missed.
    const double log_mean = top + std::log2(estimate.mean);
    const double mean = std::exp2(log_mean);
    const double radius = std::sqrt(std::log(40.) / (2. * samples));
    auto witness = [&](double log_y) {
        return 2. * log_purity - std::clamp(log_y, -log_z, 0.);
    };
    return {log_purity, log_mean, witness(log_mean), estimate.error() / (estimate.mean * std::log(2.)),
            witness(std::log2(std::min(1., mean + radius))),
            witness(mean > radius ? std::log2(mean - radius) : -log_z), samples};
}
// Renyi-2 U(1) entanglement asymmetry of Ares, Murciano and Calabrese,
// doi:10.1038/s41467-023-37747-8. Charge dephasing retains matrix entries
// with equal bra and ket particle numbers. The log is taken per input state.
} // namespace magicq
