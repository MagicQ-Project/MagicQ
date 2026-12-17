#pragma once
#include "core/views.hpp"

namespace magicq::detail {
SupportMoments support_moments(const StateView &, unsigned threads, std::size_t max_elements);
SupportMoments support_moments(const DensityView &, unsigned threads, std::size_t max_elements);
} // namespace magicq::detail
