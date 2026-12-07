#pragma once

#include "states.hpp"

namespace magicq {
struct ThreadTiming {
    unsigned threads;
    double median_seconds;
};
struct ThreadTuning {
    unsigned fastest_threads;
    std::vector<ThreadTiming> timings;
};
ThreadTuning tune_threads(const State &, const std::vector<unsigned> &candidates, unsigned rounds = 5);
ThreadTuning tune_threads(const Density &, const std::vector<unsigned> &candidates,
                          unsigned rounds = 5);
} // namespace magicq
