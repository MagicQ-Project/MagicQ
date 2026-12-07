#pragma once

#include "version.hpp"
#include <complex>
#include <cstddef>
#include <vector>

namespace magicq {
using Complex = std::complex<double>;
using Amplitudes = std::vector<Complex>;
// Same name and type as before. The value follows version.hpp, e.g. "0.1.0".
inline constexpr char version[] = MAGICQ_VERSION_STRING;
} // namespace magicq
