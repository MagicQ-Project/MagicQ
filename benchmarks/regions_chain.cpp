// Compare equal-output interval and cached-prefix sweeps on a noisy spin chain.
// CLI: regions_chain N max_length depth seed repeats [direct_length=3]
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <magicq/magicq.hpp>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <sys/resource.h>

using namespace magicq;
namespace {
using Clock = std::chrono::steady_clock;
using Rows = std::vector<Moments>;

double elapsed(Clock::time_point t) {
    return std::chrono::duration<double>(Clock::now() - t).count();
}

long peak_kib() {
    rusage usage{};
    if (getrusage(RUSAGE_SELF, &usage))
        throw std::runtime_error("getrusage failed");
#ifdef __APPLE__
    return usage.ru_maxrss / 1024;
#else
    return usage.ru_maxrss;
#endif
}

MPO prepare(unsigned n, unsigned depth, unsigned seed, double &loss) {
    std::mt19937_64 rng(seed);
    auto angle = [&]() { return 6.283185307179586 * double(rng() >> 11) * 0x1p-53; };
    auto psi = MPS::product(std::string(n, '0'));
    Circuit c(n);
    for (unsigned layer = 0; layer < depth; ++layer) {
        for (unsigned i = 0; i < n; ++i) {
            c.ry(i, angle());
            c.rz(i, angle());
        }
        for (unsigned i = layer % 2; i + 1 < n; i += 2)
            c.cnot(i, i + 1);
    }
    // A cut is crossed at most ceil(depth/2) times, each by a rank-two CNOT.
    // Remove the roundoff-only singular values outside this analytic bound.
    auto info = psi.apply(c, {std::size_t{1} << ((depth + 1) / 2), 0});
    loss = info.discarded_weight_sum;
    if (!(loss <= 1e-20))
        throw std::runtime_error("unexpected MPS truncation");
    auto rho = MPO::pure(psi);
    for (unsigned i = 0; i < n; ++i)
        rho.depolarize(i, .03);
    return rho;
}

Complex at(const SiteTensor &a, std::size_t l, unsigned p, std::size_t r) {
    return a.data[(l * 4 + p) * a.right + r];
}

// Independent baseline. Trace both exteriors before invoking the public prefix
// routine once for every left endpoint. Cached trace vectors avoid an O(N²)
// overhead for small fixed windows. Each window is an exact partial trace of
// the physical input, so its positivity follows directly from construction.
Rows prefixes(const MPO &rho, unsigned limit) {
    const auto &sites = rho.tensors();
    unsigned n = rho.qubits();
    std::vector<Amplitudes> tail(n + 1);
    tail[n] = {1.};
    for (unsigned i = n; i-- > 0;) {
        const auto &a = sites[i];
        tail[i].resize(a.left);
        for (std::size_t l = 0; l < a.left; ++l)
            for (std::size_t r = 0; r < a.right; ++r)
                tail[i][l] += (at(a, l, 0, r) + at(a, l, 3, r)) * tail[i + 1][r];
    }
    Rows out;
    out.reserve(std::size_t(n) * limit);
    Amplitudes head{1.};
    for (unsigned i = 0; i < n; ++i) {
        const auto end = std::min(i + limit, n);
        std::vector<SiteTensor> window(sites.begin() + i, sites.begin() + end);
        const auto &a = sites[i];
        SiteTensor b{1, 4, a.right, Amplitudes(4 * a.right)};
        for (std::size_t l = 0; l < a.left; ++l)
            for (unsigned p = 0; p < 4; ++p)
                for (std::size_t r = 0; r < a.right; ++r)
                    b.data[p * a.right + r] += head[l] * at(a, l, p, r);
        head.resize(a.right);
        for (std::size_t r = 0; r < a.right; ++r)
            head[r] = at(b, 0, 0, r) + at(b, 0, 3, r);
        window.front() = std::move(b);
        const auto &last = window.back();
        SiteTensor right{last.left, 4, 1, Amplitudes(4 * last.left)};
        for (std::size_t l = 0; l < last.left; ++l)
            for (unsigned p = 0; p < 4; ++p)
                for (std::size_t r = 0; r < last.right; ++r)
                    right.data[4 * l + p] += at(last, l, p, r) * tail[end][r];
        window.back() = std::move(right);
        auto row = MPO::from_verified_tensors(std::move(window)).prefix_moments();
        out.insert(out.end(), row.begin(), row.end());
    }
    return out;
}

double delta(const Moments &a, const Moments &b) {
    return std::max({std::abs(a.purity - b.purity), std::abs(a.fourth_moment - b.fourth_moment),
                     std::abs(a.sre2 - b.sre2), std::abs(a.witness2 - b.witness2)});
}

unsigned number(const char *s) {
    std::size_t used = 0;
    auto val = std::stoul(s, &used);
    if (used != std::string(s).size() || val > 0xffffffffULL)
        throw std::invalid_argument("integer expected");
    return static_cast<unsigned>(val);
}
} // namespace

int main(int argc, char **argv) try {
    if (argc != 6 && argc != 7)
        throw std::invalid_argument("regions_chain N max_length depth seed repeats [direct_length]");
    const auto n = number(argv[1]), length = number(argv[2]), depth = number(argv[3]),
               seed = number(argv[4]), repeats = number(argv[5]);
    const unsigned direct = argc == 7 ? number(argv[6]) : 3;
    if (n < 1 || n > 1048576 || !length || length > std::min(500u, n) ||
        std::size_t(n) * length > 8000000 || !depth || depth > 4 || !repeats || direct > 5)
        throw std::invalid_argument(
            "check N, max_length, depth (1..4), repeats and direct_length (0..5)");
    std::cout << "n,max_length,depth,seed,rep,bond,loss,rows,prepare_s,moments_s,projection_s,prefix_s,"
                 "peak_kib,sum_w2,sum_margin,err_prefix,direct_checks,err_direct\n"
              << std::setprecision(17);
    for (unsigned rep = 0; rep < repeats; ++rep) {
        double loss = 0;
        const auto t = Clock::now();
        auto rho = prepare(n, depth, seed, loss);
        double tc = elapsed(t);
        std::size_t bond = 1;
        for (auto &site : rho.tensors())
            bond = std::max(bond, site.right);
        // Enlarge only the explicit benchmark budget on million-site chains.
        const auto budget = std::max<std::size_t>(2000000, std::size_t(n) * length);
        Rows result, ref;
        double tm = 0, tb = 0;
        auto measure = [&]() {
            const auto start = Clock::now();
            result = rho.interval_moments(length, budget);
            tm = elapsed(start);
        };
        auto baseline = [&]() {
            const auto start = Clock::now();
            ref = prefixes(rho, length);
            tb = elapsed(start);
        };
        if ((rep + seed) % 2) {
            baseline();
            measure();
        } else {
            measure();
            baseline();
        }
        const auto tp = Clock::now();
        auto project = rho.interval_projection(length, budget);
        auto projection_s = elapsed(tp);
        if (result.size() != ref.size() || result.size() != project.size())
            throw std::runtime_error("row count mismatch");
        double w2 = 0, margin = 0, prefix_err = 0, direct_err = 0;
        std::size_t k = 0, checks = 0;
        for (unsigned i = 0; i < n; ++i)
            for (unsigned len = 1; len <= std::min(n - i, length); ++len, ++k) {
                const auto &m = result.at(k);
                w2 += m.witness2;
                margin += project[k].second;
                prefix_err = std::max(prefix_err, delta(m, ref[k]));
                if (len > direct || !(i == 0 || i == (n - len) / 2 || i == n - len))
                    continue;
                std::vector<unsigned> keep(len);
                std::iota(keep.begin(), keep.end(), i);
                auto small = rho.reduced(keep);
                const auto &v = small.elements();
                const auto z = v[small.dimension() - 1];
                const auto u = v.front().real(), p = v.back().real();
                auto exact = 2 * (std::abs(z.real()) + std::abs(z.imag()) - std::min(u, p));
                direct_err =
                    std::max({direct_err, delta(m, moments(small)), std::abs(project[k].first - u - p),
                              std::abs(project[k].second - exact)});
                ++checks;
            }
        if (k != result.size() || !std::isfinite(w2 + margin) ||
            !(prefix_err <= 1e-9 && direct_err <= 1e-9))
            throw std::runtime_error("numerical mismatch");
        std::cout << n << ',' << length << ',' << depth << ',' << seed << ',' << rep << ',' << bond
                  << ',' << loss << ',' << k << ',' << tc << ',' << tm << ',' << projection_s << ','
                  << tb << ',' << peak_kib() << ',' << w2 << ',' << margin << ',' << prefix_err << ','
                  << checks << ',' << direct_err << std::endl;
    }
    return 0;
} catch (const std::exception &ex) {
    std::cerr << ex.what() << '\n';
    return 1;
}
