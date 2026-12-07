#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <magicq/magicq.hpp>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
namespace {
using namespace magicq;
unsigned weight(std::size_t b) {
#if defined(__clang__) || defined(__GNUC__)
    return __builtin_popcountll(b);
#else
    unsigned n = 0;
    for (; b; b &= b - 1)
        ++n;
    return n;
#endif
}
Complex entry(const State &s, std::size_t b, std::size_t x) {
    return s.amplitudes()[b] * std::conj(s.amplitudes()[b ^ x]);
}
Complex entry(const Density &s, std::size_t b, std::size_t x) {
    return s.elements()[b * s.dimension() + (b ^ x)];
}
// Keep the first two implementations in the benchmark to reproduce the comparison.
struct Reduction {
    double purity = 0;
    std::vector<double> fourth;
    explicit Reduction(unsigned n) : fourth(n + 1) {}
    void add(std::size_t x, std::size_t z, double value) {
        auto v = value * value;
        purity += v;
        fourth[weight(x | z)] += v * v;
    }
    Moments finish(double d) {
        double sum = 0;
        for (auto &v : fourth) {
            v /= d;
            sum += v;
        }
        purity /= d;
        auto m = std::log2(purity / sum);
        return {purity, sum, m, m + 2 * std::log2(purity), fourth};
    }
};
template <class S> Moments signed_stream(const S &s) {
    Reduction accum(s.qubits());
    pauli_blocks(s, [&](auto x, const auto &row) {
        for (std::size_t z = 0; z < row.size(); ++z)
            accum.add(x, z, row[z]);
    });
    return accum.finish(std::size_t{1} << s.qubits());
}
template <class S> Moments full_unsigned(const S &s) {
    auto d = std::size_t{1} << s.qubits();
    Amplitudes row(d);
    Reduction accum(s.qubits());
    for (std::size_t x = 0; x < d; ++x) {
        for (std::size_t b = 0; b < d; ++b)
            row[b] = entry(s, b, x);
        for (std::size_t stride = 1; stride < d; stride *= 2)
            for (std::size_t base = 0; base < d; base += 2 * stride)
                for (std::size_t j = 0; j < stride; ++j) {
                    auto a = row[base + j], b = row[base + j + stride];
                    row[base + j] = a + b;
                    row[base + j + stride] = a - b;
                }
        for (std::size_t z = 0; z < d; ++z)
            accum.add(x, z, weight(x & z) % 2 ? row[z].imag() : row[z].real());
    }
    return accum.finish(d);
}
template <class S>
void measure(const S &s, const std::string &repr, unsigned rounds, unsigned threads) {
    const auto expected = signed_stream(s);
    const std::array<const char *, 4> names = {"signed_full", "unsigned_full", "paired_serial",
                                               "paired_parallel"};
    for (unsigned r = 0; r <= rounds; ++r)
        for (unsigned offset = 0; offset < 4; ++offset) {
            auto method = (offset + r) % 4;
            auto start = std::chrono::steady_clock::now();
            auto v = method == 0   ? signed_stream(s)
                     : method == 1 ? full_unsigned(s)
                                   : moments(s, method == 2 ? 1 : threads);
            auto seconds =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            if (std::abs(v.purity - expected.purity) > 1e-9 || std::abs(v.sre2 - expected.sre2) > 1e-9)
                throw std::runtime_error("kernel disagreement");
            for (std::size_t k = 0; k < v.weight_fourth.size(); ++k)
                if (std::abs(v.weight_fourth[k] - expected.weight_fourth[k]) > 1e-9)
                    throw std::runtime_error("weight spectrum disagreement");
            if (r)
                std::cout << repr << ',' << s.qubits() << ',' << names[method] << ','
                          << (method == 3 ? threads : 1) << ',' << r << ',' << std::setprecision(12)
                          << seconds << ',' << v.sre2 << '\n';
        }
}
unsigned positive(const char *s) {
    std::size_t n = 0;
    auto v = std::stoul(s, &n);
    if (s[0] == '-' || !v || v > 1000 || s[n])
        throw std::invalid_argument("positive integer required");
    return static_cast<unsigned>(v);
}
} // namespace
int main(int argc, char **argv) {
    try {
        if (argc != 5)
            throw std::invalid_argument("usage: magicq_kernels pure|mixed n repetitions threads");
        using namespace magicq;
        std::string kind = argv[1];
        auto n = positive(argv[2]), r = positive(argv[3]), t = positive(argv[4]);
        if ((kind != "pure" && kind != "mixed") || n > 18 || (kind == "mixed" && n > 12))
            throw std::invalid_argument("invalid benchmark case");
        std::mt19937_64 rng(41);
        auto draw = [&]() { return double(rng() >> 11) * 0x1.0p-52 - 1; };
        Amplitudes v(std::size_t{1} << n);
        double norm = 0;
        for (auto &z : v) {
            z = {draw(), draw()};
            norm += std::norm(z);
        }
        for (auto &z : v)
            z /= std::sqrt(norm);
        State psi(std::move(v));
        std::cout << "representation,qubits,method,threads,repeat,seconds,M2_bits\n";
        if (kind == "pure")
            measure(psi, kind, r, t);
        else {
            auto rho = Density::pure(psi);
            for (unsigned q = 0; q < n; ++q)
                rho.depolarize(q, 0.12);
            measure(rho, kind, r, t);
        }
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
