#pragma once
// Private knobs of the scalar fourth-moment kernel. Only the kernel benchmark and its tests
// include this header; the public entry points are magicq::fourth_moment in magicq.hpp.
#include <magicq/magic.hpp>

namespace magicq::detail {
struct FourthTuning {
    unsigned max_radix_log2 = 3;      // transform stages merged into one sweep: 1, 2 or 3
    std::size_t block_doubles = 4096; // work-array cache block in doubles, 0 = one block
};
// Same value as fourth_moment up to rounding. threads = 0 selects the automatic count.
double fourth_moment_tuned(const State &, unsigned threads, const FourthTuning &);
double fourth_moment_tuned(const Density &, unsigned threads, const FourthTuning &);
} // namespace magicq::detail
