#include "workers.hpp"
#include <algorithm>
#include <charconv>
#include <cstdlib>
#include <cstring>
#if defined(__linux__)
#include <sched.h>
#endif

namespace magicq::detail {
unsigned automatic_threads(std::size_t dim) {
    unsigned allowed = std::max(1u, std::thread::hardware_concurrency());
#if defined(__linux__)
    cpu_set_t affinity;
    if (sched_getaffinity(0, sizeof(affinity), &affinity) == 0 && CPU_COUNT(&affinity) > 0)
        allowed = std::min(allowed, static_cast<unsigned>(CPU_COUNT(&affinity)));
#endif
    if (const char *raw = std::getenv("SLURM_CPUS_PER_TASK")) {
        unsigned allocated = 0;
        auto end = raw + std::strlen(raw);
        auto parsed = std::from_chars(raw, end, allocated);
        if (parsed.ec == std::errc{} && parsed.ptr == end && allocated)
            allowed = std::min(allowed, allocated);
    }
    // Small FWHT workloads can cost less than starting a team.
    return static_cast<unsigned>(std::min<std::size_t>(allowed, std::max<std::size_t>(1, dim / 256)));
}
} // namespace magicq::detail
