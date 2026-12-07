// Tobias Haug and Poetri Sonya Tarabunga, arXiv:2504.18098v1, Fig. 4;
// doi:10.1038/s41534-026-01189-z. W2 = ln(P^3/F) in nats for the left block.
// The ground state is a finite open-chain MPS; all tabulated subsystems are
// mixed unless the measured purity equals one.
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <magicq/magicq.hpp>
#include <numeric>
#include <stdexcept>
#include <vector>

int main(int argc, char **argv) try {
    using namespace magicq;
    if (argc < 7 || argc > 9)
        throw std::invalid_argument("usage: magicq_mixed_prefix n h cap cutoff prefix_length "
                                    "dense|replica [workspace_elements], or sample shots seed");
    unsigned n = std::stoul(argv[1]), cap = std::stoul(argv[3]), length = std::stoul(argv[5]);
    double h = std::stod(argv[2]), cutoff = std::stod(argv[4]);
    const std::string method = argv[6];
    if (n < 4 || n > 256 || !cap || !length || length > n || !std::isfinite(h) || h < 0 ||
        !(cutoff >= 0 && cutoff < 1) || (method != "dense" && method != "replica" && method != "sample") ||
        (method == "sample" ? argc != 9 : argc > 8) ||
        (method == "dense" && length > 12))
        throw std::invalid_argument(
            "invalid input; the dense-prefix study supports blocks up to 12 qubits");
    auto initial = MPS::product(std::string(n, '0'));
    if (h <= 1) {
        Circuit cat(n);
        cat.h(0);
        for (unsigned i = 1; i < n; ++i)
            cat.cnot(i - 1, i);
        for (unsigned i = 0; i < n; ++i)
            cat.h(i);
        initial.apply(cat, {2, 1e-14});
    }
    DmrgOptions opts;
    opts.sweeps = 12;
    opts.krylov_dimension = 32;
    opts.tolerance = 1e-10;
    opts.initial_jitter = 0;
    opts.truncation = {cap, cutoff};
    auto gs = dmrg(OperatorMPO::ising(n, h, 1., false, .5), initial, opts);
    const double energy = OperatorMPO::ising(n, h).expectation(gs.state).real();
    const double parity =
        OperatorMPO::pauli_sum({{1., std::string(n, 'Z')}}).expectation(gs.state).real();
    if (std::abs(parity - 1) > 1e-5)
        throw std::runtime_error("failed to reach even parity");
    std::size_t bond = 0;
    for (const auto &t : gs.state.tensors())
        bond = std::max(bond, t.right);
    if (method == "sample") {
        const auto draws = std::stoull(argv[7]), seed = std::stoull(argv[8]);
        const auto result = MPO::pure(gs.state).sample_witness2(draws, seed, length);
        const double ln2 = std::log(2.);
        double direct = std::numeric_limits<double>::quiet_NaN();
        if (length <= 12) {
            std::vector<unsigned> keep(length);
            std::iota(keep.begin(), keep.end(), 0u);
            const auto block = gs.state.reduced(keep);
            direct = 3 * std::log(block.purity()) - std::log(fourth_moment(block));
        }
        std::cout << std::setprecision(17)
                  << "n,h,cap,cutoff,ell,bond,energy,parity,sweeps,residual,shots,seed,"
                     "log2_purity,log2_mean_pauli_sq,w2_nats,w2_delta_se_nats,"
                     "w2_lower95_nats,w2_upper95_nats,direct_w2_nats\n"
                  << n << ',' << h << ',' << cap << ',' << cutoff << ',' << length << ',' << bond
                  << ',' << energy << ',' << parity << ',' << gs.sweep_energies.size() << ','
                  << gs.max_local_residual << ',' << draws << ',' << seed << ',' << result.log2_purity
                  << ',' << result.log2_mean_pauli_sq << ',' << ln2 * result.witness_bits << ','
                  << ln2 * result.standard_error_bits << ',' << ln2 * result.lower_95_bits << ','
                  << ln2 * result.upper_95_bits << ',' << direct << '\n';
        return 0;
    }
    std::vector<Moments> series;
    const auto budget = argc == 8 ? std::stoull(argv[7]) : 2000000ULL;
    if (method == "replica")
        series = MPO::pure(gs.state).prefix_moments(length, budget);
    std::cout << "n,h,cap,cutoff,method,ell,bond,energy,parity,sweeps,residual,discarded,"
                 "purity,fourth,s2_nats,mixed_sre2_nats,w2_nats\n"
              << std::setprecision(16);
    for (unsigned ell = 1; ell <= length; ++ell) {
        double p = 0, f = 0;
        if (!series.empty()) {
            p = series[ell - 1].purity;
            f = series[ell - 1].fourth_moment;
        }
        if (method == "dense" || ell <= 5) {
            std::vector<unsigned> keep(ell);
            std::iota(keep.begin(), keep.end(), 0u);
            auto rho = gs.state.reduced(keep);
            double direct_p = rho.purity(), direct_f = fourth_moment(rho);
            if (!series.empty() &&
                (std::abs(p - direct_p) > 1e-9 * direct_p || std::abs(f - direct_f) > 1e-9 * direct_f))
                throw std::runtime_error("prefix replica differs from dense subsystem");
            p = direct_p;
            f = direct_f;
        }
        const double logp = std::log(p), logf = std::log(f);
        std::cout << n << ',' << h << ',' << cap << ',' << cutoff << ',' << method << ',' << ell << ','
                  << bond << ',' << energy << ',' << parity << ',' << gs.sweep_energies.size() << ','
                  << gs.max_local_residual << ',' << gs.last_discarded_weight_sum << ',' << p << ','
                  << f << ',' << -logp << ',' << logp - logf << ',' << 3 * logp - logf << '\n';
    }
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
