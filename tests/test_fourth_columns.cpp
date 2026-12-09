// Independent checks of the scalar fourth moment F = 2^-n sum_P tr(rho P)^4.
// Reference values come from explicit Pauli strings (no transform), from closed forms
// (stabilizer states, T product states, the maximally mixed state) and from the separate
// Pauli-moment routine. Every cache-block and radix setting below must agree with them, and
// the value must not depend on the worker count.
#include "magic/fourth_kernel.hpp"
#include "magic/fourth_tuning.hpp"
#include <cmath>
#include <complex>
#include <cstdint>
#include <iostream>
#include <magicq/magicq.hpp>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace magicq;

namespace {
unsigned parity(std::size_t b) {
    unsigned p = 0;
    for (; b; b &= b - 1)
        p ^= 1u;
    return p;
}
unsigned weight(std::size_t b) {
    unsigned w = 0;
    for (; b; b &= b - 1)
        ++w;
    return w;
}
// tr(rho X^x Z^z) i^{|x & z|} with rho given by its matrix elements m(b', b).
template <class Element> long double brute(unsigned n, Element &&m) {
    const std::size_t d = std::size_t{1} << n;
    long double sum = 0;
    for (std::size_t x = 0; x < d; ++x)
        for (std::size_t z = 0; z < d; ++z) {
            std::complex<long double> e = 0;
            for (std::size_t b = 0; b < d; ++b) {
                const std::complex<long double> v = m(b, b ^ x);
                e += parity(b & z) ? -v : v;
            }
            static const std::complex<long double> phase[4] = {{1, 0}, {0, 1}, {-1, 0}, {0, -1}};
            e *= phase[weight(x & z) % 4];
            if (std::abs(e.imag()) > 1e-12L)
                throw std::runtime_error("brute-force Pauli expectation is not real");
            const long double r2 = e.real() * e.real();
            sum += r2 * r2;
        }
    return sum / d;
}
long double brute(const State &s) {
    const auto &a = s.amplitudes();
    return brute(s.qubits(), [&](std::size_t r, std::size_t c) {
        return std::complex<long double>(a[r]) * std::conj(std::complex<long double>(a[c]));
    });
}
long double brute(const Density &rho) {
    const auto &e = rho.elements();
    const std::size_t d = rho.dimension();
    return brute(rho.qubits(),
                 [&](std::size_t r, std::size_t c) { return std::complex<long double>(e[r * d + c]); });
}
State random_state(unsigned n, bool real, std::mt19937_64 &rng) {
    Amplitudes v(std::size_t{1} << n);
    std::normal_distribution<double> normal;
    double sq = 0;
    for (auto &z : v) {
        z = {normal(rng), real ? 0. : normal(rng)};
        sq += std::norm(z);
    }
    for (auto &z : v)
        z /= std::sqrt(sq);
    return State(std::move(v));
}
// A random Clifford circuit on |0...0>; without S gates every amplitude stays real.
State stabilizer(unsigned n, bool complex_phases, std::mt19937_64 &rng) {
    State s = State::zero(n);
    Circuit c(n);
    std::uniform_int_distribution<unsigned> qubit(0, n - 1), gate(0, complex_phases ? 5 : 4);
    for (unsigned q = 0; q < n; ++q)
        c.h(q);
    for (unsigned k = 0; k < 6 * n; ++k) {
        const unsigned a = qubit(rng);
        unsigned b = qubit(rng);
        if (b == a)
            b = (a + 1) % n;
        switch (gate(rng)) {
        case 0:
            c.h(a);
            break;
        case 1:
            if (n > 1)
                c.cz(a, b);
            break;
        case 2:
            if (n > 1)
                c.cnot(a, b);
            break;
        case 3:
            c.x(a);
            break;
        case 4:
            c.z(a);
            break;
        default:
            c.s(a);
            break;
        }
    }
    c.apply(s);
    return s;
}
void close(long double actual, long double expected, double tol, const std::string &label) {
    if (!std::isfinite(double(actual)) || std::abs(actual - expected) > tol * std::abs(expected))
        throw std::runtime_error(label + ": " + std::to_string(double(actual)) + " vs " +
                                 std::to_string(double(expected)));
}
const unsigned radices[] = {1u, 2u, 3u};
const std::size_t blocks[] = {0u, 4u, 16u, 19u, 32u, 64u, 128u, 1024u, 4096u};

// Count the family shapes for which a tuning selects the column pass.
std::size_t column_shapes_pure(unsigned n, const detail::FourthTuning &t, bool real) {
    using namespace detail::fourth;
    const std::size_t d = std::size_t{1} << n;
    if (d < 2 * K)
        return 0;
    const std::size_t chunks = d / K;
    return (columns(chunks, K, t).width != 0) + (columns(chunks, real ? K / 2 : K, t).width != 0) +
           (columns(chunks / 2, real ? K : 2 * K, t).width != 0);
}
std::size_t column_shapes_mixed(unsigned n, const detail::FourthTuning &t, bool real) {
    using namespace detail::fourth;
    const std::size_t d = std::size_t{1} << n;
    if (d < 2 * T)
        return 0;
    return (columns(d / T, real ? T + (T - 1) * T / 2 : T * T, t).width != 0) +
           (columns(d / T / 2, real ? T * T : 2 * T * T, t).width != 0);
}
std::size_t column_uses = 0, plain_uses = 0;

template <class S>
void check(const S &s, long double expected, double tol, const std::string &label, bool real,
           bool mixed) {
    const double value = fourth_moment(s);
    close(value, expected, tol, label + " default");
    for (unsigned threads : {1u, 2u, 3u, 4u, 5u, 8u})
        if (fourth_moment(s, threads) != value)
            throw std::runtime_error(label + ": value depends on the worker count");
    for (unsigned radix : radices)
        for (std::size_t block : blocks) {
            const detail::FourthTuning t{radix, block};
            const std::size_t shapes = mixed ? column_shapes_mixed(s.qubits(), t, real)
                                             : column_shapes_pure(s.qubits(), t, real);
            (shapes ? column_uses : plain_uses) += 1;
            const double v1 = detail::fourth_moment_tuned(s, 1, t);
            close(v1, expected, tol,
                  label + " radix " + std::to_string(radix) + " block " + std::to_string(block));
            if (detail::fourth_moment_tuned(s, 3, t) != v1)
                throw std::runtime_error(label + ": tuned value depends on the worker count");
        }
}
} // namespace

int main() try {
    std::mt19937_64 rng(20261210);
    // Explicit Pauli strings, every register size of the plain and chunked paths.
    for (unsigned n = 1; n <= 8; ++n)
        for (bool real : {false, true}) {
            const auto a = random_state(n, real, rng);
            check(a, brute(a), 1e-12, "pure n=" + std::to_string(n) + (real ? " real" : " complex"),
                  real, false);
            if (n <= 7) {
                const auto rho = Density::mixture({.37, .63}, {a, random_state(n, real, rng)});
                check(rho, brute(rho), 1e-12,
                      "mixed n=" + std::to_string(n) + (real ? " real" : " complex"), real, true);
            }
        }
    {
        const auto a = random_state(9, false, rng);
        check(a, brute(a), 1e-12, "pure n=9 complex", false, false);
    }
    // Stabilizer states have F = 1; T^{(x)n}|+> has F = (3/4)^n.
    for (unsigned n = 1; n <= 12; ++n)
        for (bool complex_phases : {false, true}) {
            const auto s = stabilizer(n, complex_phases, rng);
            bool real = true;
            for (auto z : s.amplitudes())
                real = real && z.imag() == 0.0;
            check(s, 1.0L, 1e-12, "stabilizer n=" + std::to_string(n), real, false);
        }
    for (unsigned n = 1; n <= 12; ++n) {
        State s = State::zero(n);
        Circuit c(n);
        for (unsigned q = 0; q < n; ++q)
            c.h(q).t(q);
        c.apply(s);
        check(s, std::pow(0.75L, n), 1e-12, "T product n=" + std::to_string(n), false, false);
    }
    for (unsigned n = 1; n <= 7; ++n)
        check(Density::maximally_mixed(n), std::ldexp(1.0L, -int(n)), 1e-12,
              "maximally mixed n=" + std::to_string(n), true, true);
    // Larger registers against the Pauli-moment routine (paired half blocks, no shared code
    // with the scalar kernel).
    for (unsigned n : {10u, 11u, 12u})
        for (bool real : {false, true}) {
            const auto a = random_state(n, real, rng);
            check(a, moments(a).fourth_moment, 1e-12, "pure moments n=" + std::to_string(n), real,
                  false);
        }
    {
        const auto a = random_state(9, false, rng), b = random_state(9, false, rng);
        const auto rho = Density::mixture({.37, .63}, {a, b});
        check(rho, moments(rho).fourth_moment, 1e-12, "mixed moments n=9", false, true);
    }
    if (!column_uses || !plain_uses)
        throw std::runtime_error("tunings did not exercise both the column and the sweep path");
    std::cout << "fourth moment: brute force, closed forms and worker counts agree (" << column_uses
              << " column-pass and " << plain_uses << " sweep-only settings)\n";
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
