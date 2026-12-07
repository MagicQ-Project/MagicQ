#include <magicq/states.hpp>
#include "core/detail.hpp"

namespace magicq {
using namespace detail;

Amplitudes xxz_hamiltonian(unsigned n, double delta, double exchange) {
    require(n > 0 && std::isfinite(delta) && std::isfinite(exchange), "invalid XXZ parameters");
    auto d = dim(n);
    Amplitudes h(mul(d, d));
    for (std::size_t b = 0; b < d; ++b)
        for (unsigned q = 0; q + 1 < n; ++q) {
            bool opposite = ((b >> q) ^ (b >> (q + 1))) & 1;
            h[b * d + b] += (opposite ? -1 : 1) * exchange * delta / 4;
            if (opposite)
                h[(b ^ (std::size_t{3} << q)) * d + b] += exchange / 2;
        }
    return h;
}
State evolve_exact(const State &s, const Amplitudes &h, double time) {
    require(std::isfinite(time), "time must be finite");
    auto e = eigen(s.qubits(), h);
    auto d = s.amplitudes().size();
    Amplitudes result(d);
    for (std::size_t k = 0; k < d; ++k) {
        Complex c = 0;
        for (std::size_t j = 0; j < d; ++j)
            c += std::conj(e.vectors(j, k)) * s.amplitudes()[j];
        c *= std::polar(1.0, -time * e.values[k]);
        for (std::size_t j = 0; j < d; ++j)
            result[j] += c * e.vectors(j, k);
    }
    return State(std::move(result));
}
Density gibbs(unsigned n, const Amplitudes &h, double beta) {
    require(std::isfinite(beta), "beta must be finite");
    auto e = eigen(n, h);
    auto d = dim(n);
    Amplitudes a(mul(d, d));
    double z = 0;
    auto reference = beta >= 0 ? e.values.front() : e.values.back();
    for (std::size_t k = 0; k < d; ++k) {
        double w = std::exp(-beta * (e.values[k] - reference));
        z += w;
        for (std::size_t i = 0; i < d; ++i)
            for (std::size_t j = 0; j < d; ++j)
                a[i * d + j] += w * e.vectors(i, k) * std::conj(e.vectors(j, k));
    }
    for (auto &v : a)
        v /= z;
    return Density::from_matrix(n, std::move(a));
}
} // namespace magicq
