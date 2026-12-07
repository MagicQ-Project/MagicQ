// The single-qubit analytic case is Eq. (C10) of Haug and Tarabunga,
// arXiv:2504.18098v1, doi:10.1038/s41534-026-01189-z.
#include <magicq/magic.hpp>
#include <cmath>
#include <iostream>
#include <magicq/models.hpp>
#include <random>
#include <stdexcept>

using namespace magicq;
namespace {
void close_to(double a, double b, double tol = 2e-11) {
    if (!(std::abs(a - b) <= tol))
        throw std::runtime_error("mismatch: " + std::to_string(a) + " vs " + std::to_string(b));
}
void check_coefficients(const PauliDensity &out, const Density &expected) {
    for (std::size_t x = 0; x < expected.dimension(); ++x)
        for (std::size_t z = 0; z < expected.dimension(); ++z)
            close_to(out.coefficient(x, z), pauli_expectation(expected, x, z), 2e-12);
}
void channel_test() {
    std::mt19937_64 rng(5207);
    auto a = State::zero(4), b = a;
    Circuit(4).h(0).t(0).cnot(0, 3).h(1).rx(2, .71).rz(3, .22).apply(a);
    Circuit(4).x(1).h(0).cnot(0, 2).rx(3, -.54).apply(b);
    auto rho = Density::mixture({.3, .7}, {a, b});
    auto tab = PauliDensity::from_density(rho);
    check_coefficients(tab, rho);
    auto puretab = PauliDensity::zero(4);
    auto purerho = Density::pure(State::zero(4));
    Circuit c(4);
    c.h(0).t(0).rx(2, 1.72).cnot(3, 1).cnot(0, 2);
    c.apply(puretab);
    c.apply(purerho);
    check_coefficients(puretab, purerho);
    Amplitudes fourier(16);
    for (unsigned i = 0; i < 4; ++i)
        for (unsigned j = 0; j < 4; ++j)
            fourier[i * 4 + j] = std::polar(.5, .5 * std::acos(-1.) * i * j);
    for (auto &g : {Gate({3, 1}, fourier), Gate({1, 3}, fourier), haar_charge_gate(0, 3, rng),
                    c.gates()[3], c.gates()[4]}) {
        tab.apply(g, .041);
        rho.apply(g);
        for (auto q : g.sites())
            rho.depolarize(q, .041);
        check_coefficients(tab, rho);
    }
    tab.depolarize(1, .48);
    rho.depolarize(1, .48);
    check_coefficients(tab, rho);
    tab.apply(c.gates()[3], 1.);
    rho.apply(c.gates()[3]);
    for (auto q : c.gates()[3].sites())
        rho.depolarize(q, 1.);
    check_coefficients(tab, rho);
}
void witness_test() {
    auto psi = State::zero(1);
    Circuit(1).h(0).t(0).apply(psi);
    auto rho = Density::pure(psi);
    rho.depolarize(0, .18);
    auto tab = PauliDensity::from_density(rho);
    const std::vector<double> orders{.5, 1. - 1e-7, 1., 1. + 1e-7, 1.5, 2., 3., 1e4};
    auto out = mixed_witnesses(rho, orders);
    auto second = mixed_witnesses(tab, orders);
    double v = .82 * .82 / 2;
    double purity = (1 + 2 * v) / 2;
    for (std::size_t j = 0; j < orders.size(); ++j) {
        auto a = orders[j];
        const double h =
            std::abs(a - 1) < 1e-6
                ? (a == 1 ? -2 * v * std::log2(v) / (1 + 2 * v)
                          : std::log1p(2 * v * std::expm1((a - 1) * std::log(v)) / (1 + 2 * v)) /
                                ((1 - a) * std::log(2.)))
                : std::log2((1 + 2 * std::pow(v, a)) / (1 + 2 * v)) / (1 - a);
        close_to(out[j].corrected_sre, h);
        close_to(out[j].witness, h + 2 * std::log2(purity));
        close_to(out[j].filtered_witness.value(), std::log2(2 * .82 * .82));
        close_to(second[j].witness, out[j].witness);
        close_to(second[j].filtered_witness.value(), out[j].filtered_witness.value());
    }
    close_to(out[5].witness, moments(rho).witness2);
    for (auto m : mixed_witnesses(Density::maximally_mixed(2), orders)) {
        close_to(m.witness, -4.);
        if (m.filtered_witness)
            throw std::runtime_error("filtered witness undefined at zero nonidentity weight");
    }
    try {
        (void)mixed_witnesses(tab, {.4999});
    } catch (const std::invalid_argument &) {
        return;
    }
    throw std::runtime_error("invalid witness order accepted");
}
} // namespace
int main() try {
    channel_test();
    witness_test();
    std::cout << "Pauli transfer, independent noisy gates, and mixed witnesses verified\n";
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
