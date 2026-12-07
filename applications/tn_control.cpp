// Independent finite-chain controls for Lami and Collura, PRL 131, 180401, Figs. 3(a), 4.
// Every reported entropy density is in nats per site. The fidelity uses the full state vector.
#include "ising_preparation.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>

using namespace magicq;
namespace {
unsigned bits(unsigned x) {
    unsigned count = 0;
    while (x) {
        x &= x - 1;
        ++count;
    }
    return count;
}
struct DenseGround {
    State state;
    double energy;
    double residual;
    unsigned iterations;
};

// H = -sum_j X_j X_{j+1} - h sum_j Z_j on a ring. A bit with value one is a down spin.
// In the even sector bit zero is determined by the other n-1 bits. The shifted -H has
// nonnegative entries and connects every even bit pattern, so a positive initial
// vector converges to its Perron ground vector. The reported residual is for H itself.
DenseGround even_ground(unsigned n, double h) {
    const unsigned size = 1u << (n - 1);
    const double shift = n * (1 + h) + 1;
    std::vector<unsigned> flips(n);
    for (unsigned j = 0; j < n; ++j)
        flips[j] = ((1u << j) | (1u << ((j + 1) % n))) >> 1;
    std::vector<double> diagonal(size), v(size, 1. / std::sqrt(double(size))), hv(size);
    for (unsigned i = 0; i < size; ++i) {
        const unsigned upper_ones = bits(i);
        const unsigned ones = upper_ones + upper_ones % 2;
        diagonal[i] = -h * (double(n) - 2. * ones);
    }
    for (unsigned iteration = 1; iteration <= 6000; ++iteration) {
        for (unsigned i = 0; i < size; ++i) {
            double value = diagonal[i] * v[i];
            for (unsigned flip : flips)
                value -= v[i ^ flip];
            hv[i] = value;
        }
        const double energy = std::inner_product(v.begin(), v.end(), hv.begin(), 0.);
        double variance = 0., norm = 0.;
        for (unsigned i = 0; i < size; ++i) {
            const double error = hv[i] - energy * v[i];
            variance += error * error;
            hv[i] = shift * v[i] - hv[i];
            norm += hv[i] * hv[i];
        }
        const double residual = std::sqrt(variance);
        if (residual < 2e-12 * n) {
            Amplitudes full(2 * size);
            for (unsigned i = 0; i < size; ++i)
                full[2 * i + (bits(i) % 2)] = v[i];
            return {State(std::move(full)), energy, residual, iteration};
        }
        const double inv = 1. / std::sqrt(norm);
        for (unsigned i = 0; i < size; ++i)
            v[i] = hv[i] * inv;
    }
    throw std::runtime_error("even-sector ground-state iteration did not meet the residual bound");
}

void ising(unsigned n, double h, unsigned cap, double cutoff, std::uint64_t seed) {
    if (n < 4 || n > 14 || n % 2 || !std::isfinite(h) || h < 0 || !cap ||
        !std::isfinite(cutoff) || cutoff < 0 || cutoff >= 1)
        throw std::invalid_argument("use an even 4..14-site ring, h >= 0, a positive cap and cutoff in [0,1)");
    const auto ground = even_ground(n, h);
    const auto dmrg = magicq_paper::ground_chain(n, h, {cap, cutoff}, seed);
    if (std::abs(ground.energy - dmrg.exact_energy) > 1e-9)
        throw std::runtime_error("dense even-sector energy fails the analytic finite-ring check");
    const State state = dmrg.psi.state();
    Complex overlap{};
    for (std::size_t i = 0; i < state.amplitudes().size(); ++i)
        overlap += std::conj(ground.state.amplitudes()[i]) * state.amplitudes()[i];
    const auto ref_entropy = renyi_entropies(ground.state, {1., 2.});
    const auto variational_entropy = renyi_entropies(state, {1., 2.});
    const double nats_per_site = std::log(2.) / n;
    std::cout << "n,h,cap,cutoff,seed,reference_energy,jw_energy,reference_residual,iterations,"
                 "dmrg_energy,dmrg_sweeps,dmrg_local_residual,dmrg_discarded,fidelity,"
                 "reference_m1,reference_m2,dmrg_m1,dmrg_m2\n"
              << n << ',' << h << ',' << cap << ',' << cutoff << ',' << seed << ',' << ground.energy
              << ',' << dmrg.exact_energy << ',' << ground.residual << ',' << ground.iterations << ','
              << dmrg.energy << ',' << dmrg.sweeps << ',' << dmrg.residual << ',' << dmrg.discarded
              << ',' << std::norm(overlap) << ',' << nats_per_site * ref_entropy[0] << ','
              << nats_per_site * ref_entropy[1] << ',' << nats_per_site * variational_entropy[0] << ','
              << nats_per_site * variational_entropy[1] << '\n';
}

void phase(unsigned n, unsigned pairs, std::size_t shots, std::uint64_t seed, bool timing) {
    if (n < 2 || n > 100 || !pairs || pairs > 7 || pairs > n / 2 || !shots)
        throw std::invalid_argument("use 2..100 sites, 1..7 crossing pairs within the chain, and positive shots");
    auto state = MPS::product(std::string(n, '0'));
    Circuit c(n);
    for (unsigned j = 0; j < n; ++j)
        c.h(j).t(j);
    // Disjoint Clifford CNOT pairs cross the centre cut. Each pair has Schmidt rank two.
    const unsigned middle = n / 2;
    for (unsigned k = 0; k < pairs; ++k)
        c.cnot(middle - pairs + k, middle + k);
    const auto info = state.apply(c, {1u << pairs, 1e-14});
    const auto bond = state.tensors()[middle - 1].right;
    if (bond != (1u << pairs) || info.discarded_weight_sum > 1e-11)
        throw std::runtime_error("preparation did not retain its predicted Schmidt rank");
    std::vector<std::size_t> counts(n + 1);
    double max_roundoff = 0.;
    const auto start = std::chrono::steady_clock::now();
    const auto samples = state.sample_paulis(shots, seed);
    const auto seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    for (const auto &sample : samples) {
        const double score = -sample.log_squared_expectation / std::log(2.);
        const long k = std::lround(score);
        max_roundoff = std::max(max_roundoff, std::abs(score - k));
        if (k < 0 || k > long(n) || max_roundoff > 1e-7)
            throw std::runtime_error("sample falls outside the analytic Clifford-invariant support");
        ++counts[std::size_t(k)];
    }
    if (timing) {
        std::cout << "n,crossing_pairs,centre_bond,shots,seed,seconds,max_roundoff\n"
                  << n << ',' << pairs << ',' << bond << ',' << shots << ',' << seed << ','
                  << seconds << ',' << max_roundoff << '\n';
        return;
    }
    // For a single T state, Pi_I=1/2 and Pi_X=Pi_Y=1/4. The number of X/Y
    // factors is Binomial(n,1/2); Clifford conjugation permutes the Pauli labels.
    std::cout << "n,crossing_pairs,centre_bond,discarded,shots,seed,k,count,probability,max_roundoff\n";
    double probability = std::ldexp(1., -int(n));
    for (unsigned k = 0; k <= n; ++k) {
        std::cout << n << ',' << pairs << ',' << bond << ',' << info.discarded_weight_sum << ','
                  << shots << ',' << seed << ',' << k << ',' << counts[k] << ',' << probability << ','
                  << max_roundoff << '\n';
        probability *= double(n - k) / (k + 1);
    }
}
} // namespace

int main(int argc, char **argv) try {
    std::cout << std::setprecision(16);
    const std::string mode = argc > 1 ? argv[1] : "";
    if (argc == 7 && mode == "ising") {
        ising(std::stoul(argv[2]), std::stod(argv[3]), std::stoul(argv[4]),
              std::stod(argv[5]), std::stoull(argv[6]));
    } else if (argc == 6 && (mode == "phase" || mode == "phase-timing")) {
        phase(std::stoul(argv[2]), std::stoul(argv[3]), std::stoull(argv[4]), std::stoull(argv[5]),
              mode == "phase-timing");
    } else {
        throw std::invalid_argument("usage: magicq_tn_control ising sites h cap cutoff seed | "
                                    "phase|phase-timing sites pairs shots seed");
    }
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
