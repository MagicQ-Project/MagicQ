#pragma once

#include <complex>
#include <cstddef>
#include <vector>

namespace magicq {
using Complex = std::complex<double>;
using Amplitudes = std::vector<Complex>;
inline constexpr char version[] = "v0";
} // namespace magicq
