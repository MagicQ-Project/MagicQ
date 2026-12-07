#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <random>
#include <stdexcept>
#include <vector>

namespace magicq::study {
// Xiao and Ryu, arXiv:2606.13606v1, Eqs. (S62)–(S63). The untruncated
// Gaussian field has covariance 0.04 exp[-(i-j)^2/32] on the open site labels.
inline std::vector<double> charge_factor(unsigned n) {
    if (!n || n > 512)
        throw std::invalid_argument("initial field supports 1..512 sites");
    // A direct factor of this Gaussian Toeplitz kernel. Write q=exp(-1/16)
    // and p[k]=product_{j=1..k}(1-q^j). Then
    // L[i,j]=0.2 exp[-(i-j)^2/32] p[i]/(sqrt(p[j]) p[i-j]).
    // This follows by the finite q-binomial product identity; unlike subtractive
    // Cholesky it never subtracts nearly equal covariance matrix elements.
    std::vector<double> p(n, 1.), l(std::size_t(n) * n);
    for (unsigned i = 1; i < n; ++i)
        p[i] = p[i - 1] * (-std::expm1(-double(i) / 16));
    for (unsigned i = 0; i < n; ++i)
        for (unsigned j = 0; j <= i; ++j) {
            const double r = double(i - j);
            l[std::size_t(i) * n + j] =
                .2 * std::exp(-r * r / 32) * p[i] / (std::sqrt(p[j]) * p[i - j]);
        }
    return l;
}
inline std::vector<double> initial_charge_field(unsigned n, std::mt19937_64 &rng) {
    auto l = charge_factor(n);
    if (n <= 16) {
        // Retain the original arithmetic and seeded period/open control samples
        // on the sizes used in v0.2.0; the covariance residual there is <1e-15.
        for (unsigned i = 0; i < n; ++i)
            for (unsigned j = 0; j <= i; ++j) {
                double r = double(i) - j, v = .04 * std::exp(-r * r / 32);
                for (unsigned k = 0; k < j; ++k)
                    v -= l[i * n + k] * l[j * n + k];
                l[i * n + j] = i == j ? std::sqrt(std::max(v, 1.e-16)) : v / l[j * n + j];
            }
    }
    std::normal_distribution<double> normal;
    std::vector<double> noise(n), eta(n);
    for (auto &v : noise)
        v = normal(rng);
    for (unsigned i = 0; i < n; ++i)
        for (unsigned j = 0; j <= i; ++j)
            eta[i] += l[i * n + j] * noise[j];
    return eta;
}
} // namespace magicq::study
