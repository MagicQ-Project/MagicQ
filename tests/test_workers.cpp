#include "parallel/workers.hpp"
#include <array>
#include <stdexcept>

int main() {
    using magicq::detail::automatic_threads;
    using magicq::detail::run_workers;
    if (automatic_threads(1) != 1 || automatic_threads(4096) > 2)
        return 1;
    std::array<int, 4> counts{};
    run_workers(counts.size(), [&](std::size_t id, const std::atomic<bool> &) {
        ++counts[id];
    });
    for (auto count : counts)
        if (count != 1)
            return 2;
    // Fail on the caller as well as on a spawned thread. The original exception
    // must reach the calling code after all workers finish.
    for (unsigned workers : {1u, 4u}) {
        std::atomic<unsigned> finished{0};
        try {
            run_workers(workers, [&](std::size_t id, const std::atomic<bool> &) {
                if (id == workers - 1)
                    throw std::range_error("worker failure");
                ++finished;
            });
            return 3;
        } catch (const std::range_error &) {
            if (finished != workers - 1)
                return 4;
        }
    }
}
