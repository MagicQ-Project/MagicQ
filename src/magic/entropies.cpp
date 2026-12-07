#include <magicq/magic.hpp>
#include "core/detail.hpp"

namespace magicq {
using namespace detail;

std::vector<double> renyi_entropies(const State &s, const std::vector<double> &orders,
                                    double zero_tolerance) {
    if (zero_tolerance == -1)
        zero_tolerance = 32 * std::numeric_limits<double>::epsilon() * std::max(1u, s.qubits());
    require(std::isfinite(zero_tolerance) && zero_tolerance >= 0 && zero_tolerance < 1,
            "Pauli zero tolerance must be in [0,1)");
    for (double a : orders)
        require(a > 0 && std::isfinite(a), "Renyi orders must be positive and finite");
    std::vector<long double> sums(orders.size());
    const long double d = dim(s.qubits());
    pauli_blocks(s, [&](auto x, const auto &block) {
        for (std::size_t z = 0; z < block.size(); ++z) {
            const double r = (x == 0 && z == 0) ? 1. : block[z];
            if (std::abs(r) <= zero_tolerance)
                continue;
            const long double v = std::min(1.0L, static_cast<long double>(r) * r);
            for (std::size_t k = 0; k < orders.size(); ++k) {
                long double q = orders[k];
                if (q == 1)
                    sums[k] -= v * std::log2(v);
                else if (std::abs(q - 1) < 1e-4)
                    sums[k] += v * std::expm1((q - 1) * std::log(v));
                else
                    sums[k] += std::pow(v, q);
            }
        }
    });
    std::vector<double> out(orders.size());
    for (std::size_t k = 0; k < out.size(); ++k) {
        const long double q = orders[k];
        if (q == 1)
            out[k] = sums[k] / d;
        else if (std::abs(q - 1) < 1e-4)
            out[k] = std::log1p(sums[k] / d) / ((1 - q) * std::log(2.0L));
        else
            out[k] = std::log2(sums[k] / d) / (1 - q);
    }
    return out;
}
} // namespace magicq
