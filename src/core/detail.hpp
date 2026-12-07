#pragma once
#include <magicq/types.hpp>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace magicq::detail {
inline void require(bool ok, const char *message) {
    if (!ok)
        throw std::invalid_argument(message);
}
inline std::size_t mul(std::size_t a, std::size_t b) {
    if (b && a > std::numeric_limits<std::size_t>::max() / b)
        throw std::length_error("dimension overflow");
    return a * b;
}
inline std::size_t dim(unsigned n) {
    if (n >= std::numeric_limits<std::size_t>::digits)
        throw std::length_error("too many qubits for a dense index");
    return std::size_t{1} << n;
}
inline unsigned logdim(std::size_t d) {
    require(d && !(d & (d - 1)), "dimension must be a nonzero power of two");
    unsigned n = 0;
    while (d > 1) {
        d >>= 1;
        ++n;
    }
    return n;
}
inline unsigned pop(std::size_t x) {
#if defined(__GNUC__) || defined(__clang__)
    return static_cast<unsigned>(__builtin_popcountll(x));
#else
    unsigned k = 0;
    while (x) {
        x &= x - 1;
        ++k;
    }
    return k;
#endif
}
inline Complex iphase(unsigned power) {
    static const Complex phase[4] = {{1, 0}, {0, 1}, {-1, 0}, {0, -1}};
    return phase[power & 3u];
}
inline void probability(double p) {
    require(std::isfinite(p) && p >= 0 && p <= 1, "probability outside [0,1]");
}
inline void finite(const Complex *a, std::size_t size) {
    for (std::size_t k = 0; k < size; ++k)
        require(std::isfinite(a[k].real()) && std::isfinite(a[k].imag()),
                "non-finite matrix or amplitude");
}
inline void finite(const Amplitudes &a) {
    finite(a.data(), a.size());
}
void validate_kraus(std::size_t dimension, const std::vector<Amplitudes> &operators);
void check_sites(unsigned n, const std::vector<unsigned> &sites);
std::size_t extract(std::size_t bits, const std::vector<unsigned> &sites);
struct Matrix { // internal column-major matrix layout
    std::size_t rows = 0, cols = 0;
    Amplitudes data;
    Matrix() = default;
    Matrix(std::size_t m, std::size_t n) : rows(m), cols(n), data(mul(m, n)) {}
    Complex &operator()(std::size_t i, std::size_t j) {
        return data[i + rows * j];
    }
    Complex operator()(std::size_t i, std::size_t j) const {
        return data[i + rows * j];
    }
};
Matrix gemm(const Matrix &a, const Matrix &b, bool adj_a = false, bool adj_b = false);
struct Svd {
    Matrix u;
    std::vector<double> s;
    Matrix vh;
};
Svd svd(Matrix a, bool vectors = true);
// Return factors of a = left*right with orthonormal columns in left (QR)
// or orthonormal rows in right (LQ). No singular weights are discarded.
std::pair<Matrix, Matrix> orthogonal_split(const Matrix &a, bool orthonormal_rows);
struct Eigensystem {
    std::vector<double> values;
    Matrix vectors;
};
Eigensystem eigen(unsigned n, const Amplitudes &row_major, bool vectors = true);
// The same on borrowed row-major storage of `size` elements.
Eigensystem eigen(unsigned n, const Complex *row_major, std::size_t size, bool vectors);
double entropy_bits(const std::vector<double> &probabilities);
double frob(const Matrix &m);
} // namespace magicq::detail
