// Independent finite-ring check of Xiao & Ryu, arXiv:2606.13606v1, Fig. 1(e).
#include <magicq/magic.hpp>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <magicq/models.hpp>
using namespace magicq;
int main(int argc, char **argv) try {
    if (argc != 4)
        throw std::invalid_argument("usage: magicq_onset_check even_sites circuits seed");
    unsigned n = std::stoul(argv[1]);
    std::size_t shots = std::stoull(argv[2]);
    if (n < 4 || n > 20 || n % 2 || shots < 2)
        throw std::invalid_argument("use 4..20 even sites and at least two circuits");
    std::mt19937_64 rng(std::stoull(argv[3]));
    std::normal_distribution<double> g;
    double f1[4] = {}, f2[4] = {}, m1[4] = {}, m2[4] = {};
    for (std::size_t s = 0; s < shots; ++s) {
        auto psi = State::zero(n);
        for (unsigned q = 0; q < n; ++q) { // a Haar-random qubit
            Complex a(g(rng), g(rng)), b(g(rng), g(rng));
            double r = std::sqrt(std::norm(a) + std::norm(b));
            a /= r;
            b /= r;
            psi.apply({{q}, {a, -std::conj(b), b, std::conj(a)}});
        }
        for (unsigned k = 0; k <= 3; ++k) {
            if (k) // sublayer k: bonds (0,1),(2,3).. or (1,2),(3,4)..
                for (unsigned i = (k - 1) % 2; i < n; i += 2)
                    psi.apply(haar_charge_gate(i, (i + 1) % n, rng));
            double f = moments(psi).fourth_moment, m = -std::log2(f);
            f1[k] += f;
            f2[k] += f * f;
            m1[k] += m;
            m2[k] += m * m;
        }
    }
    auto exact = annealed_brickwork_onset();
    std::puts("k  annealed  se        quenched  se        infinite");
    for (unsigned k = 0; k <= 3; ++k) {
        double f = f1[k] / shots, m = m1[k] / shots, c = n * std::log(2.);
        double fe = std::sqrt((f2[k] / shots - f * f) / (shots - 1));
        double me = std::sqrt((m2[k] / shots - m * m) / (shots - 1));
        std::printf("%u  %.6f  %.6f  %.6f  %.6f  %.6f\n", k,
                    -std::log2(f) / n, fe / (f * c), m / n, me / n,
                    exact[k]);
    }
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
