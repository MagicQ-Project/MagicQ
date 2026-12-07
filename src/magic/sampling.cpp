#include "pauli_transform.hpp"
#include <numeric>
#include <random>
#include <unordered_map>

namespace magicq {
using namespace detail;

BlockMoment sample_fourth_blocks(const State &state, std::size_t draws, std::uint64_t seed) {
    const auto d = state.amplitudes().size();
    require(draws >= 2, "sample at least two XOR families");
    const auto population = d - 1;
    // The complete population has no sampling error. Its scalar reduction
    // reuses the deterministic cache-blocked kernel, including the x=0 term.
    if (draws >= population)
        return {fourth_moment(state), 0.};
    std::vector<double> diagonal_family(d);
    for (std::size_t i = 0; i < d; ++i)
        diagonal_family[i] = state.probability(i);
    fwht(diagonal_family);
    double fixed = 0;
    for (double value : diagonal_family) {
        const double square = value * value;
        fixed += square * square;
    }

    const auto count = draws;
    std::mt19937_64 random(seed);
    // Partial Fisher--Yates from an identity array. For a small sample only
    // indices overwritten by swaps need storage. Both paths consume identical
    // random integers, preserving existing seeds and mask order.
    const bool sparse_shuffle = count < population / 8;
    std::unordered_map<std::size_t, std::size_t> moved;
    if (sparse_shuffle)
        moved.reserve(count);
    std::vector<std::size_t> masks;
    if (!sparse_shuffle) {
        masks.resize(population);
        std::iota(masks.begin(), masks.end(), 1);
    }

    Amplitudes half(d / 2);
    double mean = 0, centered_sum = 0;
    for (std::size_t k = 0; k < count; ++k) {
        std::size_t mask;
        if (sparse_shuffle) {
            std::uniform_int_distribution<std::size_t> choose(k, population - 1);
            auto j = choose(random);
            const auto old_j = moved.find(j), old_k = moved.find(k);
            mask = old_j == moved.end() ? j + 1 : old_j->second;
            const auto replacement = old_k == moved.end() ? k + 1 : old_k->second;
            if (j != k)
                moved[j] = replacement;
            moved.erase(k);
        } else {
            std::uniform_int_distribution<std::size_t> choose(k, population - 1);
            std::swap(masks[k], masks[choose(random)]);
            mask = masks[k];
        }
        paired_block(state, mask, half);
        double value = 0;
        for (const auto entry : half) {
            const double a = entry.real() * entry.real(), b = entry.imag() * entry.imag();
            value += 16 * (a * a + b * b);
        }
        const double delta = value - mean;
        mean += delta / (k + 1);
        centered_sum += delta * (value - mean);
    }

    const double correction = 1. - double(count) / population;
    const double error =
        (double(population) / d) * std::sqrt(correction * centered_sum / (double(count) * (count - 1)));
    return {(fixed + population * mean) / d, error};
}
} // namespace magicq
