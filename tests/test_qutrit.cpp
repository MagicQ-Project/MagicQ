// Direct phase-point summation, independently of the library's radix-three transform.
#include <cmath>
#include <iostream>
#include <limits>
#include <magicq/magicq.hpp>
#include <random>
#include <stdexcept>

namespace {
using namespace magicq;
void close(double a, double b) {
    if (!(std::abs(a-b) < 2e-11))
        throw std::runtime_error("qutrit Wigner norm mismatch");
}
template<class F> void invalid(F call) {
    try { call(); }
    catch (const std::invalid_argument &) { return; }
    throw std::runtime_error("invalid qutrit register accepted");
}

double direct_mana(const Amplitudes &rho, std::size_t d) {
    const double angle = 2 * std::acos(-1.) / 3;
    const Complex phase[] = {1., std::polar(1., angle), std::polar(1., -angle)};
    double norm = 0;
    for (std::size_t q = 0; q < d; ++q)
        for (std::size_t p = 0; p < d; ++p) {
            Complex entry = 0;
            for (std::size_t y = 0; y < d; ++y) {
                std::size_t row = 0, column = 0, dot = 0;
                for (std::size_t power = 1; power < d; power *= 3) {
                    auto pos = (q/power)%3, mom = (p/power)%3, delta = (y/power)%3;
                    row += power * ((pos+3-delta)%3);
                    column += power * ((pos+delta)%3);
                    dot += mom * delta;
                }
                entry += rho[row*d+column] * phase[dot%3];
            }
            close(entry.imag(), 0.);
            norm += std::abs(entry.real())/d;
        }
    return std::log2(norm);
}
Amplitudes state_vector(std::size_t d, std::mt19937_64 &engine) {
    std::normal_distribution<double> draw;
    Amplitudes psi(d);
    double norm = 0;
    for (auto &value : psi) {
        value = {draw(engine), draw(engine)};
        norm += std::norm(value);
    }
    for (auto &value : psi)
        value /= std::sqrt(norm);
    return psi;
}
} // namespace

int main() try {
    using namespace magicq;
    std::mt19937_64 engine(73);
    for (const std::size_t d : {1, 3, 9, 27}) {
        const auto psi = state_vector(d, engine), other = state_vector(d, engine);
        Amplitudes pure(d*d), mixture(d*d);
        for (std::size_t i = 0; i < d; ++i)
            for (std::size_t j = 0; j < d; ++j) {
                pure[i*d+j] = psi[i]*std::conj(psi[j]);
                mixture[i*d+j] = .37*pure[i*d+j] + .63*other[i]*std::conj(other[j]);
            }
        close(mana_qutrit_state(psi), direct_mana(pure, d));
        close(mana_qutrit(pure), mana_qutrit_state(psi));
        close(mana_qutrit(mixture), direct_mana(mixture, d));
    }
    // The Strange tensor power gives a phase-space L1 norm of (5/3)^m.
    Amplitudes product{1.};
    const double a = 1/std::sqrt(2.);
    for (unsigned m = 1; m <= 6; ++m) {
        Amplitudes expanded(product.size()*3);
        for (std::size_t index = 0; index < product.size(); ++index) {
            expanded[3*index+1] = a*product[index];
            expanded[3*index+2] = -a*product[index];
        }
        product = std::move(expanded);
        close(mana_qutrit_state(product), m*std::log2(5./3));
    }
    invalid([] { mana_qutrit_state({}); });
    invalid([] { mana_qutrit_state({1.,0.}); });
    invalid([] { mana_qutrit_state({0.,1.,1.}); });
    invalid([] { mana_qutrit_state({std::numeric_limits<double>::quiet_NaN(),0.,0.}); });
    invalid([] { mana_qutrit({1., 0., 0., 0.}); });
    invalid([] { mana_qutrit({1.1,0.,0.,0.,-.1,0.,0.,0.,0.}); });
    std::cout << "Direct qutrit phase points verified\n";
} catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
}
