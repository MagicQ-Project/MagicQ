// Discrete Wigner function of Gross, doi:10.1063/1.2393152, and mana of
// Veitch et al., doi:10.1088/1367-2630/16/1/013009. For a fixed position the
// momenta form a radix-three Fourier transform; compare Sierant, Vallès-Muns
// and Garcia-Saez, doi:10.22331/q-2026-04-10-2059, Secs. 3.3 and 3.4.
#include <magicq/magic.hpp>
#include "core/detail.hpp"
#include <Eigen/Cholesky>

namespace magicq {
namespace {
using namespace detail;

void check_dimension(std::size_t d) {
    require(d > 0, "empty qutrit register");
    while (d > 1) {
        require(d % 3 == 0, "dimension must be a power of three");
        d /= 3;
    }
}

// Enumerate q-y and q+y in the digit group (Z/3Z)^m. The lower k digits
// already have all of their assignments when the next digit is appended.
void position_pairs(std::size_t q, std::vector<std::size_t> &lo, std::vector<std::size_t> &hi) {
    lo[0] = hi[0] = q;
    for (std::size_t step = 1; step < lo.size(); step *= 3) {
        const auto digit = (q / step) % 3;
        const auto old = digit * step;
        const auto increment = ((digit + 1) % 3) * step;
        const auto decrement = ((digit + 2) % 3) * step;
        for (std::size_t j = 0; j < step; ++j) {
            const auto left = lo[j] - old;
            const auto right = hi[j] - old;
            lo[j + step] = left + decrement;
            hi[j + step] = right + increment;
            lo[j + 2 * step] = left + increment;
            hi[j + 2 * step] = right + decrement;
        }
    }
}

// Unnormalised transform. A Hermitian input makes every final Wigner entry
// real, even though intermediate butterflies are generally complex.
void transform_momenta(Amplitudes &row) {
    const double sin120 = std::sqrt(3.) / 2;
    for (std::size_t step = 1; step < row.size(); step *= 3)
        for (std::size_t base = 0; base < row.size(); base += 3 * step)
            for (std::size_t k = 0; k < step; ++k) {
                const auto i = base + k;
                const Complex a = row[i], b = row[i + step], c = row[i + 2 * step];
                const Complex sum = b + c, diff = b - c;
                const Complex midpoint = a - .5 * sum;
                const Complex rotated(-sin120 * diff.imag(), sin120 * diff.real());
                row[i] = a + sum;
                row[i + step] = midpoint + rotated;
                row[i + 2 * step] = midpoint - rotated;
            }
}

template <class MatrixEntry> double wigner_mana(std::size_t d, const MatrixEntry &entry) {
    Amplitudes row(d);
    std::vector<std::size_t> lo(d), hi(d);
    long double norm = 0;
    for (std::size_t q = 0; q < d; ++q) {
        position_pairs(q, lo, hi);
        for (std::size_t y = 0; y < d; ++y)
            row[y] = entry(lo[y], hi[y]);
        transform_momenta(row);
        double row_norm = 0;
        for (const auto value : row)
            row_norm += std::abs(value.real());
        norm += row_norm;
    }
    return static_cast<double>(std::log2(norm / d));
}
} // namespace

double mana_qutrit_state(const Amplitudes &psi) {
    const auto d = psi.size();
    check_dimension(d);
    finite(psi);
    long double norm = 0;
    for (const auto value : psi)
        norm += std::norm(value);
    require(std::abs(norm - 1) < 1e-9, "qutrit state must have unit norm");
    return wigner_mana(d, [&](auto row, auto col) { return psi[row] * std::conj(psi[col]); });
}

double mana_qutrit(const Amplitudes &rho) {
    require(!rho.empty(), "empty qutrit density matrix");
    const auto dimension = std::llround(std::sqrt(static_cast<long double>(rho.size())));
    const auto d = static_cast<std::size_t>(dimension);
    require(mul(d, d) == rho.size(), "qutrit density must be square");
    check_dimension(d);
    finite(rho);
    double trace = 0;
    for (std::size_t i = 0; i < d; ++i) {
        trace += rho[i * d + i].real();
        for (std::size_t j = 0; j <= i; ++j)
            require(std::abs(rho[i * d + j] - std::conj(rho[j * d + i])) < 1e-10,
                    "qutrit density must be Hermitian");
    }
    require(std::abs(trace - 1) < 1e-9, "qutrit density must have unit trace");
    // Factor a shifted copy in place. The shift admits rank-deficient densities.
    // Column-major lower-triangle storage lets Eigen use its blocked CPU kernel.
    {
        using RowMajor = Eigen::Matrix<Complex, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
        Eigen::MatrixXcd shifted = Eigen::Map<const RowMajor>(rho.data(), d, d);
        shifted.diagonal().array() += 1e-10;
        Eigen::LLT<Eigen::Ref<Eigen::MatrixXcd>> check(shifted);
        require(check.info() == Eigen::Success, "qutrit density must be positive semidefinite");
    }
    return wigner_mana(d, [&](auto row, auto col) { return rho[row * d + col]; });
}
} // namespace magicq
