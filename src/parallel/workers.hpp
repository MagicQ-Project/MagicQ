#pragma once

#include <atomic>
#include <cstddef>
#include <exception>
#include <thread>
#include <vector>

namespace magicq::detail {
// Automatic worker count for a dense transform of this dimension.
unsigned automatic_threads(std::size_t dimension);

// The calling thread handles partition zero. A worker failure requests cancellation;
// all started threads are joined before an exception can cross this boundary.
template <class Work> void run_workers(std::size_t count, Work &&work) {
    std::atomic<bool> cancelled{false};
    if (count == 1) {
        work(0, cancelled);
        return;
    }
    std::vector<std::exception_ptr> errors(count);
    std::vector<std::thread> pool;
    pool.reserve(count - 1);
    auto guarded = [&](std::size_t id) {
        try {
            work(id, cancelled);
        } catch (...) {
            errors[id] = std::current_exception();
            cancelled.store(true, std::memory_order_relaxed);
        }
    };
    try {
        for (std::size_t id = 1; id < count; ++id)
            pool.emplace_back(guarded, id);
    } catch (...) {
        cancelled.store(true, std::memory_order_relaxed);
        for (auto &thread : pool)
            thread.join();
        throw;
    }
    guarded(0);
    for (auto &thread : pool)
        thread.join();
    for (const auto &error : errors)
        if (error)
            std::rethrow_exception(error);
}
} // namespace magicq::detail
