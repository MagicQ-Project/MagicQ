#include <magicq/magic.hpp>
#include "core/detail.hpp"

namespace magicq {
using namespace detail;

// Haug and Tarabunga, arXiv:2504.18098v1, Eqs. (1)--(3) and (C1)--(C3).
namespace {
long double positive_power(long double x, long double order) {
    if (order == 2)
        return x * x;
    if (order == 3)
        return x * x * x;
    if (order == .5L)
        return std::sqrt(x);
    return std::pow(x, order);
}
template <class Visit>
std::vector<MixedWitness> mixed_from(unsigned n, const std::vector<double> &orders, Visit visit) {
    for (double order : orders)
        require(std::isfinite(order) && order >= .5, "mixed witnesses require a finite order >= 1/2");
    if (orders.empty())
        return {};
    const long double ln2 = std::log(2.L);
    const long double d = dim(n);
    const bool need_log =
        std::any_of(orders.begin(), orders.end(), [](double a) { return std::abs(a - 1) < 1e-4; });
    long double weight = 0, weighted_log = 0, peak = 0;
    std::vector<long double> sums(orders.size());
    visit([&](long double r) {
        const long double v = std::min(1.L, r * r);
        if (v == 0)
            return;
        const long double lv = need_log ? std::log(v) : 0.L;
        weight += v;
        weighted_log += v * lv;
        const auto scale = std::max(peak, v);
        for (std::size_t i = 0; i < orders.size(); ++i) {
            const long double a = orders[i];
            if (a == 1)
                continue;
            if (std::abs(a - 1) < 1e-4L) {
                sums[i] += v * std::expm1((a - 1) * lv);
            } else {
                // Scale nonidentity powers separately. For large orders all
                // unscaled nonidentity terms could underflow simultaneously.
                if (v > peak)
                    sums[i] *= positive_power(peak / v, a);
                sums[i] += positive_power(v / scale, a);
            }
        }
        peak = scale;
    });
    const long double log_purity = std::log1p(weight) - std::log(d);
    std::vector<MixedWitness> result;
    result.reserve(orders.size());
    for (std::size_t i = 0; i < orders.size(); ++i) {
        const long double a = orders[i];
        long double h = 0, hf = 0;
        if (weight > 0) {
            if (a == 1) {
                h = -weighted_log / (1 + weight);
                hf = -weighted_log / weight;
            } else if (std::abs(a - 1) < 1e-4L) {
                h = std::log1p(sums[i] / (1 + weight)) / (1 - a);
                hf = std::log1p(sums[i] / weight) / (1 - a);
            } else {
                const auto log_sum = a * std::log(peak) + std::log(sums[i]);
                h = (std::log1p(std::exp(log_sum)) - std::log1p(weight)) / (1 - a);
                hf = (a / (1 - a)) * std::log(peak) + (std::log(sums[i]) - std::log(weight)) / (1 - a);
            }
        }
        MixedWitness value{orders[i], double(h / ln2), double((h + 2 * log_purity) / ln2),
                           std::nullopt};
        if (weight > 0)
            value.filtered_witness = double((hf + 2 * (std::log(weight) - std::log(d - 1))) / ln2);
        result.push_back(value);
    }
    return result;
}
} // namespace
std::vector<MixedWitness> mixed_witnesses(const Density &s, const std::vector<double> &orders) {
    return mixed_from(s.qubits(), orders, [&](auto accept) {
        pauli_blocks(s, [&](auto x, const auto &row) {
            for (std::size_t z = (x == 0); z < row.size(); ++z)
                accept(row[z]);
        });
    });
}
std::vector<MixedWitness> mixed_witnesses(const PauliDensity &s, const std::vector<double> &orders) {
    return mixed_from(s.qubits(), orders, [&](auto accept) {
        const auto &values = s.coefficients();
        for (std::size_t i = 1; i < values.size(); ++i)
            accept(values[i]);
    });
}
} // namespace magicq
