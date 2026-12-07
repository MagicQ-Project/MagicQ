#pragma once
// Read-only views of dense inputs for the exact moment kernels.
//
// The public entry points moments() and fourth_moment() take a State or a Density and run on
// views of their storage. The same kernels also run on borrowed external storage, for example
// a NumPy array, without building a State or a Density. A view neither owns nor copies its
// elements: the caller keeps the storage alive and unmodified for the whole call.
//
// borrow_state() and borrow_density() apply exactly the checks of State(Amplitudes) and
// Density::from_matrix, so a checked view always describes a valid normalized state.
// The density check is the same Hermitian eigenvalue test as Density::from_matrix and, like
// it, needs a temporary dimension x dimension workspace that is released before the moments
// are computed.
#include <magicq/magic.hpp>
#include "core/detail.hpp"

namespace magicq::detail {
struct StateView {
    const Complex *data; // 2^n amplitudes, qubit 0 is the least significant bit
    std::size_t size;
    unsigned n;
    unsigned qubits() const {
        return n;
    }
    double probability(std::size_t b) const {
        return std::norm(data[b]);
    }
};
struct DensityView {
    const Complex *data; // row-major dim x dim
    std::size_t dim;
    unsigned n;
    unsigned qubits() const {
        return n;
    }
    std::size_t dimension() const {
        return dim;
    }
    double probability(std::size_t b) const {
        return data[b * (dim + 1)].real();
    }
};
inline StateView view(const State &s) {
    return {s.amplitudes().data(), s.amplitudes().size(), s.qubits()};
}
inline DensityView view(const Density &rho) {
    return {rho.elements().data(), rho.dimension(), rho.qubits()};
}

// The validation shared by the owning constructors and the checked borrows.
void validate_state(const Complex *amplitudes, std::size_t size);
void validate_density(unsigned n, const Complex *row_major, std::size_t size);
StateView borrow_state(const Complex *amplitudes, std::size_t size);
DensityView borrow_density(const Complex *row_major, std::size_t rows, std::size_t cols);

// The kernels behind magicq::moments and magicq::fourth_moment, on views.
Moments moments(const StateView &, unsigned threads);
Moments moments(const DensityView &, unsigned threads);
double fourth_moment(const StateView &, unsigned threads);
double fourth_moment(const DensityView &, unsigned threads);
} // namespace magicq::detail
