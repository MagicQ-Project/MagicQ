// Exact state-vector check of Turkeshi, Tirrito & Sierant, doi:10.1038/s41467-025-57704-x.
// C++17 with MagicQ 0.7.0. Each row is one independent trajectory.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <magicq/magicq.hpp>
#include <mutex>
#include <numeric>
#include <random>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {
using magicq::Amplitudes;
using magicq::Complex;
using magicq::Gate;
using magicq::State;
using U64 = std::uint64_t;

U64 mix(U64 z) {
    z += 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
double uniform(std::mt19937_64 &rng) {
    return (double(rng() >> 12) + 0.5) * 0x1p-52;
}

// QR of a complex Ginibre matrix. Reorthogonalize once, and take R_jj > 0.
Gate haar(unsigned i, std::mt19937_64 &rng) {
    Amplitudes a(16);
    for (auto &z : a) {
        const double r = std::sqrt(-2 * std::log(uniform(rng)));
        const double phase = 6.28318530717958647692528676656 * uniform(rng);
        z = std::polar(r, phase);
    }
    for (unsigned j = 0; j < 4; ++j) {
        for (unsigned pass = 0; pass < 2; ++pass) {
            for (unsigned k = 0; k < j; ++k) {
                Complex overlap{};
                for (unsigned r = 0; r < 4; ++r)
                    overlap += std::conj(a[4 * r + k]) * a[4 * r + j];
                for (unsigned r = 0; r < 4; ++r)
                    a[4 * r + j] -= overlap * a[4 * r + k];
            }
        }
        double n2 = 0;
        for (unsigned r = 0; r < 4; ++r)
            n2 += std::norm(a[4 * r + j]);
        if (!(n2 > 1e-26))
            throw std::runtime_error("Singular Ginibre draw");
        for (unsigned r = 0; r < 4; ++r)
            a[4 * r + j] /= std::sqrt(n2);
    }
    return Gate({i, i + 1}, std::move(a));
}

void trajectory(unsigned n, unsigned depth, U64 sample, U64 seed, double *values, bool test = false) {
    std::mt19937_64 rng(mix(seed ^ (U64(n) << 48) ^ sample));
    auto state = State::zero(n);
    for (unsigned t = 0; t < depth; ++t) {
        double product = 1;
        for (unsigned i = t % 2; i + 1 < n; i += 2) {
            const Gate g = haar(i, rng);
            state.apply(g);
            if (test && t == 0) {
                auto pair = State::zero(2);
                pair.apply(Gate({0, 1}, g.matrix()));
                product *= magicq::fourth_moment(pair);
            }
        }
        const double z = magicq::fourth_moment(state, 1);
        if (!(z >= std::ldexp(1., -int(n)) - 1e-11 && z <= 1. + 1e-11))
            throw std::runtime_error("Fourth moment outside physical bounds");
        if (test) {
            if (t == 0 && std::abs(z - product) > 5e-12)
                throw std::runtime_error("Product law");
            auto ref = magicq::reference_moments(state);
            if (std::abs(z - ref.fourth_moment) > 5e-12 ||
                std::abs(std::log(z) + std::log(2.) * ref.sre2) > 5e-12)
                throw std::runtime_error("Reference mismatch");
        }
        values[t] = z;
    }
}

void check() {
    double z[8];
    for (unsigned n : {2, 4, 6}) {
        for (unsigned k = 0; k < 3; ++k)
            trajectory(n, 8, k, 1447, z, true);
    }
    std::mt19937_64 rng(567891);
    double x = 0, y = 0;
    for (unsigned k = 0; k < 65536; ++k) {
        const auto g = haar(0, rng);
        const double p = std::norm(g.matrix()[0]);
        x += p;
        y += p * p;
    }
    if (std::abs(x / 65536 - .25) > .005 || std::abs(y / 65536 - .1) > .004)
        throw std::runtime_error("Unitary moment mismatch");
    std::cerr << "MagicQ " << magicq::version
              << ": direct Pauli sum, product law and Haar entry moments passed\n";
}
// Direct parity sums and the paired XOR–FWHT both return the same scalar.
// Use one thread per method and share each depth-eight input between methods.
double direct(const State &state) {
    const auto &v = state.amplitudes();
    const std::size_t d = v.size();
    Amplitudes row(d);
    double sum = 0;
    for (std::size_t x = 0; x < d; ++x) {
        for (std::size_t i = 0; i < d; ++i)
            row[i] = v[i] * std::conj(v[i ^ x]);
        for (std::size_t z = 0; z < d; ++z) {
            Complex coeff{};
            for (std::size_t i = 0; i < d; ++i) {
                std::uint64_t a = z & i;
                a ^= a >> 8;
                a ^= a >> 4;
                coeff += ((0x6996u >> (a & 15)) & 1) ? -row[i] : row[i];
            }
            const double square = std::norm(coeff);
            sum += square * square;
        }
    }
    return sum / d;
}

void benchmark() {
    std::cout << "n,repeat,direct_ms,magicq_ms,direct_z,magicq_z\n" << std::setprecision(16);
    std::mt19937_64 rng(240703929);
    for (unsigned n : {6, 8, 10}) {
        for (unsigned rep = 0; rep < 6; ++rep) {
            auto state = State::zero(n);
            for (unsigned t = 0; t < 8; ++t)
                for (unsigned i = t % 2; i + 1 < n; i += 2)
                    state.apply(haar(i, rng));
            double value[2], elapsed[2];
            for (unsigned turn = 0; turn < 2; ++turn) {
                auto method = (turn + rep) % 2;
                auto start = std::chrono::steady_clock::now();
                value[method] = method ? magicq::fourth_moment(state, 1) : direct(state);
                elapsed[method] =
                    1e3 *
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            }
            if (std::abs(value[0] - value[1]) > 1e-12)
                throw std::runtime_error("Moment mismatch");
            if (rep)
                std::cout << n << "," << rep << "," << elapsed[0] << "," << elapsed[1] << ","
                          << value[0] << "," << value[1] << std::endl;
        }
    }
}
} // namespace

int main(int argc, char **argv) try {
    if (argc == 2 && std::string(argv[1]) == "--bench") {
        benchmark();
        return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--test") {
        check();
        return 0;
    }
    if (argc < 4 || argc > 7)
        throw std::runtime_error("Usage: ed N COUNT WORKERS [FIRST [SEED [DEPTH]]]");
    unsigned n = std::stoul(argv[1]), workers = std::stoul(argv[3]);
    U64 count = std::stoull(argv[2]), first = argc >= 5 ? std::stoull(argv[4]) : 0;
    const U64 seed = argc >= 6 ? std::stoull(argv[5]) : 240703929;
    const unsigned depth = argc >= 7 ? std::stoul(argv[6]) : 20;
    if (n < 2 || n % 2 || n > 24 || !depth || depth > 500 || !workers || workers > 1024 || !count ||
        count > 10000000 || first >= (1ULL << 48) - count)
        throw std::runtime_error("Invalid parameters");
    auto start = std::chrono::steady_clock::now();
    std::vector<double> a(count * depth);
    std::atomic<U64> next{0};
    std::vector<std::thread> pool;
    std::mutex lock;
    std::exception_ptr error;
    for (unsigned i = 0; i < workers; i++)
        pool.emplace_back([&] {
            try {
                for (;;) {
                    U64 index = next++;
                    if (index >= count)
                        break;
                    trajectory(n, depth, first + index, seed, &a[index * depth]);
                }
            } catch (...) {
                std::lock_guard<std::mutex> guard(lock);
                error = std::current_exception();
                next.store(count);
            }
        });
    for (auto &worker : pool)
        worker.join();
    if (error)
        std::rethrow_exception(error);
    std::cerr << "magicq=" << magicq::version << " n=" << n << " samples=" << count
              << " first=" << first << " depth=" << depth << " seed=" << seed << " threads=" << workers
              << " seconds="
              << std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count()
              << "\n";
    std::cout << std::setprecision(17) << "n,seed,sample";
    for (unsigned t = 1; t <= depth; t++)
        std::cout << ",z" << t;
    std::cout << "\n";
    for (U64 i = 0; i < count; i++) {
        std::cout << n << "," << seed << "," << first + i;
        for (unsigned t = 0; t < depth; t++)
            std::cout << "," << a[i * depth + t];
        std::cout << "\n";
    }
    if (!std::cout)
        throw std::runtime_error("Write failed");
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
}
