#pragma once

#include <magicq/magic.hpp>
#include "core/detail.hpp"
#include "core/views.hpp"

namespace magicq::detail {
// Walsh transforms of XOR diagonals: Huang, Li, Lee & Zhong,
// doi:10.1103/f7ss-6tl1. The related HadaMAG approach is discussed by
// Sierant, Vallès-Muns & Garcia-Saez, doi:10.22331/q-2026-04-10-2059.
inline Complex diagonal(const State &s, std::size_t b, std::size_t x) {
    return s.amplitudes()[b] * std::conj(s.amplitudes()[b ^ x]);
}
inline Complex diagonal(const Density &s, std::size_t b, std::size_t x) {
    return s.elements()[b * s.dimension() + (b ^ x)];
}
inline Complex diagonal(const StateView &s, std::size_t b, std::size_t x) {
    return s.data[b] * std::conj(s.data[b ^ x]);
}
inline Complex diagonal(const DensityView &s, std::size_t b, std::size_t x) {
    return s.data[b * s.dim + (b ^ x)];
}
template <class T> void fwht(std::vector<T> &a) {
    for (std::size_t step = 1; step < a.size(); step *= 2)
        for (std::size_t base = 0; base < a.size(); base += 2 * step)
            for (std::size_t k = 0; k < step; ++k) {
                auto lo = a[base + k], hi = a[base + k + step];
                a[base + k] = lo + hi;
                a[base + k + step] = lo - hi;
            }
}
template <class Input, class Visitor>
void visit(const Input &state, std::size_t begin, std::size_t end, Visitor &&visitor) {
    auto d = dim(state.qubits());
    Amplitudes work(d);
    std::vector<double> block(d);
    for (auto x = begin; x < end; ++x) {
        for (std::size_t b = 0; b < d; ++b)
            work[b] = diagonal(state, b, x);
        fwht(work);
        for (std::size_t z = 0; z < d; ++z)
            block[z] = (iphase(pop(x & z)) * work[z]).real();
        visitor(x, block);
    }
}
template <class Input> double expect(const Input &state, std::size_t x, std::size_t z) {
    const auto d = dim(state.qubits());
    require(x < d && z < d, "Pauli mask outside the register");
    Complex value = 0;
    for (std::size_t b = 0; b < d; ++b)
        value += double((pop(b & z) & 1) ? -1 : 1) * diagonal(state, b, x);
    return (iphase(pop(x & z)) * value).real();
}

// For nonzero x, the density entries at b and b XOR x are conjugate.
// Choose one representative of each pair by clearing a pivot bit of x.
// The two Pauli expectations associated with a reduced z then equal the
// transformed real and imaginary parts times two, up to signs. Both have
// the same Pauli weight because x already contains the pivot.
template <class Input>
void paired_diagonal(const Input &state, std::size_t x, Amplitudes &half) {
    // Removing the lowest set bit gives contiguous blocks of representatives.
    const std::size_t pivot = x & (~x + 1);
    for (std::size_t group = 0; group < half.size(); group += pivot) {
        const std::size_t base = 2 * group;
        for (std::size_t k = 0; k < pivot; ++k)
            half[group + k] = diagonal(state, base + k, x);
    }
}
template <class Input>
void paired_block(const Input &state, std::size_t x, Amplitudes &half) {
    paired_diagonal(state, x, half);
    fwht(half);
}
} // namespace magicq::detail
