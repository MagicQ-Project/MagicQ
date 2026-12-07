// Independent two-copy Bell experiment for Haug & Kim, arXiv:2204.10061, Eqs. (2)--(5).
#include <cmath>
#include <iostream>
#include <magicq/magicq.hpp>
#include <random>
#include <stdexcept>

namespace {
using namespace magicq;
template <class Register> double explicit_protocol(Register copies, unsigned n) {
    const std::size_t d = std::size_t{1} << n;
    Circuit measure(2 * n);
    for (unsigned q = 0; q < n; ++q)
        measure.cnot(q, q + n).h(q);
    measure.apply(copies);
    std::vector<double> difference(d * d);
    for (std::size_t a = 0; a < d * d; ++a)
        for (std::size_t b = 0; b < d * d; ++b)
            difference[a ^ b] += copies.probability(a) * copies.probability(b);
    double anti = 0;
    for (std::size_t a = 0; a < d * d; ++a)
        for (std::size_t b = 0; b < d * d; ++b) {
            std::size_t odd = ((a / d) & (b % d)) ^ ((a % d) & (b / d));
            unsigned parity = 0;
            while (odd) {
                odd &= odd - 1;
                parity ^= 1;
            }
            if (parity)
                anti += difference[a] * difference[b];
        }
    return 2 * anti;
}
double explicit_measurements(const State &s) {
    const auto d = s.amplitudes().size();
    Amplitudes both(d * d);
    for (std::size_t a = 0; a < d; ++a)
        for (std::size_t b = 0; b < d; ++b)
            both[b * d + a] = s.amplitudes()[a] * s.amplitudes()[b];
    return explicit_protocol(State(std::move(both)), s.qubits());
}
double explicit_measurements(const Density &rho) {
    const auto d = rho.dimension(), count = d * d;
    Amplitudes both(count * count);
    for (std::size_t row = 0; row < count; ++row)
        for (std::size_t col = 0; col < count; ++col)
            both[row * count + col] = rho.elements()[(row / d) * d + col / d] *
                                      rho.elements()[(row % d) * d + col % d];
    return explicit_protocol(Density::from_matrix(2 * rho.qubits(), std::move(both)), rho.qubits());
}
void close(double a, double b) {
    if (!(std::abs(a - b) < 1e-11))
        throw std::runtime_error("Bell outcome mismatch");
}
} // namespace
int main() try {
    using namespace magicq;
    std::mt19937_64 rng(7811);
    std::normal_distribution<double> normal;
    for (unsigned n : {1u, 2u, 3u}) {
        Amplitudes v(std::size_t(1) << n);
        double norm = 0;
        for (auto &a : v) {
            a = {normal(rng), normal(rng)};
            norm += std::norm(a);
        }
        for (auto &a : v)
            a /= std::sqrt(norm);
        State state(std::move(v));
        auto result = bell_magic(state);
        auto direct = explicit_measurements(state);
        close(result.raw, direct);
        close(result.additive, -std::log2(1 - direct));
        auto rho = Density::pure(state);
        close(mixed_bell_magic(rho).corrected.additive, result.additive);
        rho.amplitude_damp(0, .23);
        rho.depolarize(n - 1, .17);
        const auto mixed = mixed_bell_magic(rho);
        const auto protocol = explicit_measurements(rho);
        const auto purity = rho.purity();
        close(mixed.purity, purity);
        close(mixed.bell.raw, protocol);
        close(mixed.bell.additive, -std::log2(1 - protocol));
        close(mixed.corrected.raw, 1. - (1. - protocol) / (purity * purity));
        close(mixed.corrected.additive, -std::log2(1 - protocol) + 2 * std::log2(purity));
        auto mixed_state = Density::maximally_mixed(n);
        close(mixed_bell_magic(mixed_state).bell.additive, 2 * n);
        close(mixed_bell_magic(mixed_state).corrected.raw, 0.);
        if (n > 1)
            Circuit(n).cnot(n - 1, 0).apply(rho);
        auto coeffs = PauliDensity::from_density(rho);
        close(mixed_bell_magic(coeffs).corrected.additive, mixed.corrected.additive);
        bool capped = false;
        try {
            (void)mixed_bell_magic(rho, rho.elements().size() - 1);
        } catch (const std::length_error &) {
            capped = true;
        }
        if (!capped)
            throw std::runtime_error("missing mixed Bell spectrum limit");
        auto t = State::plus(n);
        Circuit c(n);
        for (unsigned q = 0; q < n; ++q)
            c.t(q);
        c.apply(t);
        close(bell_magic(t).additive, n);
        close(bell_magic(State::zero(n)).raw, 0.);
    }
    // This stabilizer mixture is not a normalized stabilizer-code projector.
    // Its strictly positive corrected Bell value cannot certify nonstabilizerness.
    auto free = Density::mixture({.75,.25}, {State::zero(1), State::basis(1,1)});
    close(robustness(free), 1.);
    close(mixed_bell_magic(free).corrected.raw, .2775);
    auto projector = Density::pure(State::zero(3));
    projector.depolarize(1, 1.);
    Circuit(3).h(0).cnot(0, 1).cnot(1, 2).apply(projector);
    close(mixed_bell_magic(projector).corrected.raw, 0.);
    try {
        (void)bell_magic(State::zero(3), 63);
    } catch (const std::length_error &) {
        std::cout << "Two-copy Bell protocol verified\n";
        return 0;
    }
    throw std::runtime_error("Bell storage guard failed");
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
