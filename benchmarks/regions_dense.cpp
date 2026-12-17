// Native ablation for all-subset Pauli moments. From the repository root:
// c++ -O3 -std=c++17 -Iinclude -Isrc benchmarks/regions_dense.cpp build/libmagicq.a -pthread -o bench
// ./bench state 12 314 3 1  (kind, qubits, seed, timed repeats, workers)
// Timings include support accumulation, zeta transform and output construction.
// Both paths use the same input and support transform. The reference deliberately
// retains the full Hermitian pair during every nontrivial Walsh transform.
#include <magicq/magic.hpp>
#if __has_include("magic/fourth_kernel.hpp")
#include "magic/fourth_kernel.hpp"
#include "magic/pauli_transform.hpp"
#define MAGICQ_MATCH_RADIX
#endif
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>

namespace {
using namespace magicq;
using Clock = std::chrono::steady_clock;
using Results = std::vector<Moments>;
using Bins = std::vector<SupportMoments::Bin>;

template <class Input> SupportMoments full_rows(const Input &state, unsigned threads) {
    const auto d = std::size_t{1} << state.qubits();
#ifdef MAGICQ_MATCH_RADIX
    const auto s = detail::view(state);
    std::vector<Bins> local(threads);
    detail::run_workers(threads, [&](std::size_t t, const std::atomic<bool> &) {
        auto &bins = local[t];
        bins.resize(d);
        const auto size = d / threads, extra = d % threads;
        auto begin = t * size + std::min(t, extra);
        const auto end = begin + size + (t < extra);
        if (!begin) {
            std::vector<double> row(d);
            for (std::size_t b = 0; b < d; ++b)
                row[b] = s.probability(b);
            detail::fwht(row);
            for (std::size_t z = 0; z < d; ++z) {
                const auto v = row[z] * row[z];
                bins[z] = {v, v * v};
            }
            ++begin;
        }
        Amplitudes work(d);
        for (auto x = begin; x < end; ++x) {
            for (std::size_t b = 0; b < d; ++b)
                work[b] = detail::diagonal(s, b, x);
            detail::fourth::stages(reinterpret_cast<double *>(work.data()), 2 * d, 2, 3);
            for (std::size_t z = 0; z < d; ++z) {
                // A Pauli expectation differs from this coefficient by a unit phase.
                const double v = std::norm(work[z]);
                auto &bin = bins[x | z];
                bin.second += v;
                bin.fourth += v * v;
            }
        }
    });
    for (std::size_t t = 1; t < threads; ++t)
        for (std::size_t i = 0; i < d; ++i) {
            local[0][i].second += local[t][i].second;
            local[0][i].fourth += local[t][i].fourth;
        }
    return {std::move(local.front())};
#else
    if (threads != 1)
        throw std::invalid_argument("multiple workers require -Isrc");
    SupportMoments out{Bins(d)};
    pauli_blocks(state, [&](std::size_t x, const std::vector<double> &row) {
        for (std::size_t z = 0; z < d; ++z) {
            const auto v = row[z] * row[z];
            auto &bin = out.bins[x | z];
            bin.second += v;
            bin.fourth += v * v;
        }
    });
    return out;
#endif
}

double error(const Results &a, const Results &b) {
    if (a.size() != b.size())
        throw std::runtime_error("mismatched number of masks");
    double e = 0;
    for (std::size_t i = 0; i < a.size(); ++i)
        for (auto diff : {a[i].purity - b[i].purity, a[i].fourth_moment - b[i].fourth_moment,
                          a[i].witness2 - b[i].witness2, a[i].sre2 - b[i].sre2}) {
            if (!std::isfinite(diff) || std::abs(diff) > 1e-10)
                throw std::runtime_error("region mismatch above 1e-10");
            e = std::max(e, std::abs(diff));
        }
    return e;
}

template <class F> double seconds(F &&f) {
    const auto t = Clock::now();
    f();
    return std::chrono::duration<double>(Clock::now() - t).count();
}

State draw(unsigned n, std::mt19937_64 &rng) {
    std::normal_distribution<double> normal;
    Amplitudes a(std::size_t{1} << n);
    double norm = 0;
    for (auto &z : a) {
        z = {normal(rng), normal(rng)};
        norm += std::norm(z);
    }
    const auto scale = 1 / std::sqrt(norm);
    for (auto &z : a)
        z *= scale;
    return State(std::move(a));
}
const Density &as_density(const Density &rho) {
    return rho;
}
Density as_density(const State &s) {
    return Density::pure(s);
}

template <class Input>
void run(const Input &state, const std::string &kind, std::uint64_t seed, unsigned repeats,
         unsigned threads, bool warmup) {
    const auto n = state.qubits();
#ifdef MAGICQ_MATCH_RADIX
    const char *reference = "full_radix8";
#else
    const char *reference = "public_pauli_blocks";
#endif
    std::cout << "kind,n,seed,repeat,threads,reference,first,paired_s,full_s,max_abs_error,"
                 "purity,fourth_moment,direct_s,direct_error,noise_profiles,noise_cached_s,"
                 "noise_recomputed_s,noise_error\n"
              << std::setprecision(17);
    // One warmup for each path unless running a cold size check. Counterbalance the order on each repeat and seed.
    for (unsigned i = warmup ? 0 : 1; i <= repeats; ++i) {
        Results paired, full;
        const bool paired_first = ((i + seed) & 1) == 0;
        double ptime = 0, ftime = 0;
        for (bool p : {paired_first, !paired_first}) {
            if (p)
                ptime = seconds([&] { paired = subsystem_moments(state, threads, std::max(
                    default_support_limit, std::size_t{threads} << n)); });
            else
                ftime = seconds([&] { full = full_rows(state, threads).moments(); });
        }
        const auto e = error(full, paired);
        if (i)
            std::cout << kind << ',' << n << ',' << seed << ',' << i << ',' << threads << ','
                      << reference << ',' << (paired_first ? "paired" : "full") << ',' << ptime << ','
                      << ftime << ',' << e << ',' << paired.back().purity << ','
                      << paired.back().fourth_moment;
        if (n <= 7) {
            const auto &rho = as_density(state);
            Results direct;
            const auto direct_s = seconds([&] {
                direct.reserve(paired.size());
                for (std::size_t mask = 0; mask < paired.size(); ++mask) {
                    std::vector<unsigned> sites;
                    for (unsigned q = 0; q < n; ++q)
                        if (mask & (std::size_t{1} << q))
                            sites.push_back(q);
                    direct.push_back(moments(rho.reduced(sites), threads));
                }
            });
            const auto e_direct = error(direct, paired);
            std::vector<std::vector<double>> profiles(4, std::vector<double>(n));
            for (unsigned j = 0; j < profiles.size(); ++j)
                for (unsigned q = 0; q < n; ++q)
                    profiles[j][q] = .05 * ((q + 1) * (j + 1) % 17);
            std::vector<Results> reuse, rerun;
            // Include the one-off cost of constructing the table in the scan.
            const auto cached = seconds([&] {
                auto table = support_moments(state, threads);
                for (const auto &p : profiles)
                    reuse.push_back(table.moments(p));
            });
            const auto recompute = seconds([&] {
                for (const auto &p : profiles) {
                    auto noisy = rho;
                    for (unsigned q = 0; q < n; ++q)
                        noisy.depolarize(q, p[q]);
                    rerun.push_back(subsystem_moments(noisy, threads));
                }
            });
            double scan_error = 0;
            for (unsigned j = 0; j < profiles.size(); ++j)
                scan_error = std::max(scan_error, error(reuse[j], rerun[j]));
            if (i)
                std::cout << ',' << direct_s << ',' << e_direct << ',' << profiles.size() << ','
                          << cached << ',' << recompute << ',' << scan_error;
        } else if (i) {
            std::cout << ",,,,,,";
        }
        if (i)
            std::cout << std::endl;
    }
}
} // namespace

int main(int argc, char **argv) try {
    using namespace magicq;
    if (argc < 4 || argc > 7 || (argc == 7 && std::string(argv[6]) != "--cold"))
        throw std::invalid_argument("bench state|rank2|full n seed [repeats] [threads] [--cold]");
    const std::string kind = argv[1];
    const auto n = std::stoul(argv[2]);
    const auto seed = std::stoull(argv[3]);
    const auto repeats = argc > 4 ? std::stoul(argv[4]) : 3;
    const auto threads = argc > 5 ? std::stoul(argv[5]) : 1;
    if (n == 0 || n > 19 || (kind == "rank2" && n > 16) || (kind == "full" && n > 9) || repeats < 1 ||
        repeats > 1000 || !threads || threads > (1ul << n) || threads > 64)
        throw std::invalid_argument("invalid benchmark size or worker count");
    std::mt19937_64 rng(seed);
    if (kind == "state") {
        run(draw(n, rng), kind, seed, repeats, threads, argc != 7);
    } else if (kind == "rank2" || kind == "full") {
        const auto k = kind == "rank2" ? 2ul : 1ul << n;
        std::vector<State> states;
        for (std::size_t j = 0; j < k; ++j)
            states.push_back(draw(n, rng));
        run(Density::mixture(std::vector<double>(k, 1. / k), states), kind, seed, repeats, threads, argc != 7);
    } else
        throw std::invalid_argument("unrecognized state kind");
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
