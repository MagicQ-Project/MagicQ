#pragma once

#include "chain.hpp"
#include <array>

namespace magicq::detail {
std::vector<Amplitudes> traced_suffixes(const Chain &sites, std::size_t first_needed = 0);
std::array<Matrix, 4> pauli_transfer(const SiteTensor &site);
double replica_log2(const Chain &sites, unsigned copies, std::size_t cap);
} // namespace magicq::detail
