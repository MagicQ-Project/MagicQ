#include <magicq/magic.hpp>
#include "core/detail.hpp"
#include <magicq/parallel.hpp>
#include <chrono>

namespace magicq {
using namespace detail;

namespace {
template <class S>
ThreadTuning time_candidates(const S &state, const std::vector<unsigned> &candidates, unsigned rounds) {
    require(!candidates.empty() && rounds >= 3,
            "tuning needs candidates and at least three timed rounds");
    for (std::size_t j = 0; j < candidates.size(); ++j) {
        require(candidates[j] > 0 && std::find(candidates.begin(), candidates.begin() + j,
                                               candidates[j]) == candidates.begin() + j,
                "thread candidates must be distinct positive counts");
    }
    std::vector<std::vector<double>> timings(candidates.size());
    const auto reference = moments(state, 1);
    using Clock = std::chrono::steady_clock;
    for (std::size_t iteration = 0; iteration <= rounds; ++iteration) {
        for (std::size_t offset = 0; offset < candidates.size(); ++offset) {
            auto j = (iteration + offset) % candidates.size();
            auto before = Clock::now();
            auto value = moments(state, candidates[j]);
            auto elapsed = std::chrono::duration<double>(Clock::now() - before).count();
            require(std::abs(value.sre2 - reference.sre2) < 1e-8 * (1 + std::abs(reference.sre2)),
                    "thread tuning changed the observable");
            if (iteration)
                timings[j].push_back(elapsed);
        }
    }
    ThreadTuning result{candidates.front(), {}};
    double best = std::numeric_limits<double>::infinity();
    for (std::size_t j = 0; j < candidates.size(); ++j) {
        auto &t = timings[j];
        std::sort(t.begin(), t.end());
        double median = .5 * (t[(t.size() - 1) / 2] + t[t.size() / 2]);
        result.timings.push_back({candidates[j], median});
        if (median < best) {
            best = median;
            result.fastest_threads = candidates[j];
        }
    }
    return result;
}
} // namespace
ThreadTuning tune_threads(const State &s, const std::vector<unsigned> &candidates, unsigned rounds) {
    return time_candidates(s, candidates, rounds);
}
ThreadTuning tune_threads(const Density &s, const std::vector<unsigned> &candidates, unsigned rounds) {
    return time_candidates(s, candidates, rounds);
}
} // namespace magicq
