#include "pauli_transform.hpp"

namespace magicq {
using namespace detail;

// Haug and Kim, PRX Quantum 4, 010301, Eqs. (2)--(5), doi:10.1103/PRXQuantum.4.010301.
// For Bell labels a=(x,z), the commutation character at a is the Walsh
// character at (z,x). XOR convolution gives the law of two Bell outcomes' difference.
BellMagic bell_magic(const State &state, std::size_t max_paulis) {
    const auto &psi = state.amplitudes();
    const auto d = psi.size(), count = mul(d, d);
    if (count > max_paulis)
        throw std::length_error("Bell spectrum exceeds max_paulis");
    std::vector<double> spectrum(count);
    Amplitudes work(d);
    for (std::size_t x = 0; x < d; ++x) {
        for (std::size_t b = 0; b < d; ++b)
            work[b] = psi[b] * psi[b ^ x];
        fwht(work);
        for (std::size_t z = 0; z < d; ++z)
            spectrum[x * d + z] = std::norm(work[z]) / d;
    }
    fwht(spectrum);
    for (double &v : spectrum)
        v *= v;
    // spectrum is H(q), with q the XOR difference law. H(H(q))=count*q.
    auto differences = spectrum;
    fwht(differences);
    long double raw = 0, bias = 0;
    for (std::size_t x = 0; x < d; ++x) {
        for (std::size_t z = 0; z < d; ++z) {
            const double w = std::max(0., differences[x * d + z]);
            const double commutation = std::min(1., spectrum[z * d + x]);
            raw += w * (1. - commutation);
            bias += w * commutation;
        }
    }
    return {double(raw / count), double(-std::log2(std::min(1.L, bias / count)))};
}
// Haug and Kim, doi:10.1103/PRXQuantum.4.010301, Eqs. (2), (3), (8), (9).
// The symplectic Walsh character of one two-copy Bell outcome at Pauli u
// is (+/-)r_u^2, with a transpose sign for Y. Two independent outcomes XOR
// to give a difference with character r_u^4. Transform those characters
// back to obtain every difference probability in a single real workspace.
MixedBellMagic mixed_bell_magic(const PauliDensity &state, std::size_t max_paulis) {
    const auto &paulis = state.coefficients();
    const std::size_t count = paulis.size();
    if (count > max_paulis)
        throw std::length_error("Bell spectrum exceeds max_paulis");
    std::vector<double> differences(count);
    long double squares = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const double square = paulis[i] * paulis[i];
        squares += square;
        differences[i] = square * square;
    }
    for (std::size_t stride = 1; stride < count; stride *= 4)
        for (std::size_t base = 0; base < count; base += 4 * stride)
            for (std::size_t j = base; j < base + stride; ++j) {
                // I, X, Y, Z characters are the four single-site commutation signs.
                const double plus_ix = differences[j] + differences[j + stride];
                const double minus_ix = differences[j] - differences[j + stride];
                const double plus_yz = differences[j + 2 * stride] + differences[j + 3 * stride];
                const double minus_yz = differences[j + 2 * stride] - differences[j + 3 * stride];
                differences[j] = plus_ix + plus_yz;
                differences[j + stride] = plus_ix - plus_yz;
                differences[j + 2 * stride] = minus_ix + minus_yz;
                differences[j + 3 * stride] = minus_ix - minus_yz;
            }
    long double raw = 0, bias = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const double square = paulis[i] * paulis[i];
        const double fourth = std::min(1., square * square);
        const double weight = std::max(0., differences[i]);
        raw += weight * (1. - fourth);
        bias += weight * fourth;
    }
    const long double purity = squares / dim(state.qubits());
    const long double measured_bias = std::min(1.L, bias / count);
    const long double log_bias = std::log(measured_bias);
    const long double purity_squared = purity * purity;
    const long double corrected_raw = (purity_squared - measured_bias) / purity_squared;
    const long double corrected_bits = corrected_raw == 0 ? 0.L :
        (std::abs(corrected_raw) < .5L ? -std::log1p(-corrected_raw) / std::log(2.L) :
                                         (2 * std::log(purity) - log_bias) / std::log(2.L));
    return {{double(raw / count), double(-log_bias / std::log(2.L))},
            {double(corrected_raw), double(corrected_bits)}, double(purity)};
}
MixedBellMagic mixed_bell_magic(const Density &state, std::size_t max_paulis) {
    if (state.elements().size() > max_paulis)
        throw std::length_error("Bell spectrum exceeds max_paulis");
    return mixed_bell_magic(PauliDensity::from_density(state), max_paulis);
}
} // namespace magicq
