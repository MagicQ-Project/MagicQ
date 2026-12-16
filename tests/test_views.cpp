// Borrowed read-only views run the same moment kernels as State and Density and apply the
// same validation. Used by the Python binding for no-copy NumPy input.
#include "core/views.hpp"
#include <cmath>
#include <cstring>
#include <iostream>
#include <magicq/magic.hpp>
#include <magicq/version.hpp>
#include <random>
#include <stdexcept>
#include <string>

using namespace magicq;

namespace {
void check(bool ok, const char *label) {
    if (!ok)
        throw std::runtime_error(label);
}
Amplitudes random_state(unsigned n, std::mt19937_64 &rng) {
    Amplitudes v(std::size_t{1} << n);
    std::normal_distribution<double> normal;
    double sq = 0;
    for (auto &z : v) {
        z = {normal(rng), normal(rng)};
        sq += std::norm(z);
    }
    for (auto &z : v)
        z /= std::sqrt(sq);
    return v;
}
bool same(const Moments &a, const Moments &b) {
    return a.purity == b.purity && a.fourth_moment == b.fourth_moment && a.sre2 == b.sre2 &&
           a.witness2 == b.witness2 && a.weight_fourth == b.weight_fourth &&
           a.weight_second == b.weight_second;
}
template <class Call> std::string message(Call &&call) {
    try {
        call();
    } catch (const std::exception &error) {
        return error.what();
    }
    return {};
}
} // namespace

int main() {
    try {
        std::mt19937_64 rng(2027);
        for (unsigned n : {1u, 3u, 5u, 7u}) {
            const Amplitudes amplitudes = random_state(n, rng);
            const State psi(amplitudes);
            const auto v = detail::borrow_state(amplitudes.data(), amplitudes.size());
            check(v.data == amplitudes.data(), "state view copied its input");
            for (unsigned threads : {1u, 3u}) {
                check(same(detail::moments(v, threads), moments(psi, threads)), "state view moments");
                check(detail::fourth_moment(v, threads) == fourth_moment(psi, threads),
                      "state view fourth moment");
            }

            Density rho = Density::pure(psi);
            rho.depolarize(0, 0.3);
            const Amplitudes matrix = rho.elements();
            const auto r = detail::borrow_density(matrix.data(), rho.dimension(), rho.dimension());
            check(r.data == matrix.data(), "density view copied its input");
            check(same(detail::moments(r, 2), moments(rho, 2)), "density view moments");
            check(detail::fourth_moment(r, 2) == fourth_moment(rho, 2), "density view fourth moment");
        }

        // The checked borrows reject exactly what the owning constructors reject.
        Amplitudes bad = {1, 1};
        check(message([&] { detail::borrow_state(bad.data(), bad.size()); }) ==
                  message([&] { State{bad}; }),
              "normalization message");
        Amplitudes three = {1, 0, 0};
        check(message([&] { detail::borrow_state(three.data(), three.size()); }) ==
                  message([&] { State{three}; }),
              "dimension message");
        Amplitudes nan = {std::nan(""), 0};
        check(!message([&] { detail::borrow_state(nan.data(), nan.size()); }).empty(),
              "non-finite amplitude accepted");
        Amplitudes skew = {0.5, Complex(0, 0.1), Complex(0, 0.1), 0.5};
        check(message([&] { detail::borrow_density(skew.data(), 2, 2); }) ==
                  message([&] { Density::from_matrix(1, skew); }),
              "Hermiticity message");
        Amplitudes negative = {1.5, 0, 0, -0.5};
        check(message([&] { detail::borrow_density(negative.data(), 2, 2); }) ==
                  message([&] { Density::from_matrix(1, negative); }),
              "positivity message");
        Amplitudes rect(8, 0.);
        check(!message([&] { detail::borrow_density(rect.data(), 2, 4); }).empty(),
              "rectangular density accepted");

        check(std::strcmp(magicq::version, MAGICQ_VERSION_STRING) == 0, "version symbol");
        std::cout << "views ok, MagicQ " << magicq::version << '\n';
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "views: " << error.what() << '\n';
        return 1;
    }
}
