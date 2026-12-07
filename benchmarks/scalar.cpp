// Matched-input scalar fourth-moment benchmark. The Python driver creates both
// normalized complex128 vectors once and sends the same bytes to every backend.
#include "magic/fourth_tuning.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <magicq/magicq.hpp>
#include <stdexcept>
#include <string>
#if defined(__unix__) || defined(__APPLE__)
#include <sys/resource.h>
#endif

namespace {
using namespace magicq;
using Clock = std::chrono::steady_clock;

double rss_mib() {
#if defined(__unix__) || defined(__APPLE__)
    struct rusage u{};
    if (getrusage(RUSAGE_SELF, &u))
        return -1.;
#ifdef __APPLE__
    return double(u.ru_maxrss) / (1024. * 1024.);
#else
    return double(u.ru_maxrss) / 1024.;
#endif
#else
    return -1.;
#endif
}
State read_vector(std::istream &stream, std::size_t d) {
    Amplitudes v(d);
    for (auto &z : v) {
        double pair[2];
        if (!stream.read(reinterpret_cast<char *>(pair), sizeof(pair)))
            throw std::invalid_argument("truncated interleaved-double input");
        z = Complex(pair[0], pair[1]);
    }
    return State(std::move(v));
}
template <class S>
void measure(const S &s, const std::string &method, const std::string &kind, unsigned threads,
             unsigned rounds) {
    detail::FourthTuning tuning{};
    if (method == "radix2")
        tuning = {1, 0};
    else if (method == "radix4")
        tuning = {2, 0};
    else if (method == "radix8")
        tuning = {3, 0};
    else if (method == "blocked4")
        tuning = {2, 4096};
    else if (method != "scalar" && method != "moments" && method != "sre2")
        throw std::invalid_argument("expected scalar, sre2, moments, radix2, radix4, radix8 or blocked4");
    auto run = [&]() {
        if (method == "moments")
            return moments(s, threads).fourth_moment;
        if (method == "sre2")
            return -std::log2(fourth_moment(s, threads));
        if (method == "scalar")
            return fourth_moment(s, threads);
        return detail::fourth_moment_tuned(s, threads, tuning);
    };
    auto before = Clock::now();
    double expected = run();
    double warm = std::chrono::duration<double>(Clock::now() - before).count();
    unsigned batch = static_cast<unsigned>(std::clamp(.01 / std::max(warm, 1e-9), 1., 256.));
    std::cout << "backend,representation,n,threads,repeat,batch,seconds,fourth,peak_rss_mib\n"
              << std::setprecision(17);
    for (unsigned j = 1; j <= rounds; ++j) {
        before = Clock::now();
        double value = 0;
        for (unsigned k = 0; k < batch; ++k)
            value += run();
        double elapsed = std::chrono::duration<double>(Clock::now() - before).count() / batch;
        value /= batch;
        if (std::abs(value - expected) > 2e-12 * std::max(1e-15, std::abs(expected)))
            throw std::runtime_error("timed scalar did not reproduce the warmup");
        if (method == "sre2")
            value = std::exp2(-value); // the shared CSV schema records F; time included M2 in bits
        std::cout << "magicq_" << method << ',' << kind << ',' << s.qubits() << ',' << threads << ','
                  << j << ',' << batch << ',' << elapsed << ',' << value << ',' << rss_mib() << '\n';
    }
}
} // namespace

int main(int argc, char **argv) try {
    if (argc != 7)
        throw std::invalid_argument(
            "usage: magicq_scalar_bench method pure|mixed n threads repeats vectors.bin");
    const std::string kind = argv[2];
    if (std::string(argv[1]) == "sre2" && kind != "pure")
        throw std::invalid_argument("the uncorrected SRE benchmark requires a pure input");
    unsigned n = std::stoul(argv[3]), threads = std::stoul(argv[4]), rounds = std::stoul(argv[5]);
    if (!n || n > 20 || (kind == "mixed" && n > 12) || !rounds || !threads)
        throw std::invalid_argument("invalid benchmark arguments");
    std::ifstream stream(argv[6], std::ios::binary);
    auto a = read_vector(stream, std::size_t(1) << n), b = read_vector(stream, std::size_t(1) << n);
    if (stream.peek() != std::istream::traits_type::eof())
        throw std::invalid_argument("unexpected trailing input");
    if (kind == "pure")
        measure(a, argv[1], kind, threads, rounds);
    else if (kind == "mixed")
        measure(Density::mixture({.37, .63}, {a, b}), argv[1], kind, threads, rounds);
    else
        throw std::invalid_argument("unknown input kind");
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
