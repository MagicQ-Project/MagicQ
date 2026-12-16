// Reproducible CPU scaling probes. Timing excludes initial state preparation.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <magicq/magicq.hpp>
#include <random>
#include <stdexcept>
using namespace magicq;
using Clock = std::chrono::steady_clock;
double seconds(Clock::time_point t) {
    return std::chrono::duration<double>(Clock::now() - t).count();
}

int main(int argc, char **argv) try {
    if (argc != 5)
        throw std::invalid_argument("usage: tensor_scale tebd|tdvp|dmrg|peps N cap steps");
    std::string which = argv[1];
    unsigned n = std::stoul(argv[2]), cap = std::stoul(argv[3]), steps = std::stoul(argv[4]);
    if (n < 2 || n > 4096 || cap == 0 || !steps)
        throw std::invalid_argument("invalid dimensions");
    std::cout << std::setprecision(16);
    if (which == "peps") {
        if (n > 64)
            throw std::invalid_argument("max side 64");
        // The same random tensors are used at every bond cap for each size.
        std::mt19937_64 rng(1216);
        auto draw = [&]() { return double(rng() >> 11) * 0x1p-52 - 1.; };
        std::vector<PepsTensor> sites;
        for (unsigned i = 0; i < n * n; ++i) {
            auto y = i / n, x = i % n;
            PepsTensor a{1u + (y > 0), 1u + (x > 0), 1u + (y + 1 < n), 1u + (x + 1 < n), 2, {}};
            a.data.resize(a.left * a.right * a.up * a.down * 2);
            for (auto &z : a.data)
                z = Complex(draw(), draw()) / 2.;
            sites.push_back(std::move(a));
        }
        PEPS p(n, n, std::move(sites));
        std::string word(n * n, 'I');
        word[n * (n / 2) + n / 2] = 'Z';
        auto t = Clock::now();
        auto est = p.boundary_pauli(word, cap, 1e-12);
        if (!std::isfinite(std::abs(est.value)))
            throw std::runtime_error("invalid contraction");
        std::cout << "side,cap,seconds,peak_kept_bond,central_z,imag,local_loss_sum,exact_z\n"
                  << n << ',' << cap << ',' << seconds(t) << ',' << est.largest_bond << ','
                  << est.value.real() << ',' << est.value.imag() << ',' << est.discarded_weight_sum
                  << ',';
        if (n <= 8)
            std::cout << p.pauli_expectation(word);
        std::cout << std::endl;
        return 0;
    }
    std::string bits(n, '0');
    for (unsigned i = 1; i < n; i += 2)
        bits[i] = '1';
    auto psi = MPS::product(bits);
    auto h = OperatorMPO::xxz(n);
    Truncation tr{cap, 1e-12};
    if (which == "dmrg") {
        DmrgOptions opt;
        opt.truncation = tr;
        opt.sweeps = steps;
        auto t = Clock::now();
        auto gs = dmrg(h, psi, opt);
        std::size_t peak = 1;
        for (auto &a : gs.state.tensors())
            peak = std::max(peak, a.right);
        std::cout
            << "sites,cap,seconds,final_peak_bond,sweeps,energy,converged,max_residual,last_loss\n"
            << n << ',' << cap << ',' << seconds(t) << ',' << peak << ',' << gs.sweep_energies.size()
            << ',' << gs.sweep_energies.back() << ',' << gs.sweep_converged << ','
            << gs.max_local_residual << ',' << gs.last_discarded_weight_sum << std::endl;
        return 0;
    }
    if (which != "tebd" && which != "tdvp")
        throw std::invalid_argument("unknown method");
    TdvpOptions opt;
    opt.truncation = tr;
    double dt = 0.1;
    auto t = Clock::now();
    auto run = which == "tebd" ? tebd_xxz(psi, dt, steps, 1., 1., tr) : tdvp(h, psi, dt, steps, opt);
    double elapsed = seconds(t);
    auto block = run.state.reduced({n / 2 - 1, n / 2});
    auto m = moments(block);
    std::cout << "sites,cap,steps,dt,seconds,bond,energy_drift,loss_sum,block_purity,block_w2\n"
              << n << ',' << cap << ',' << steps << ',' << dt << ',' << elapsed << ','
              << run.largest_bond << ',' << run.energies.back() - run.energies.front() << ','
              << run.discarded_weight_sum << ',' << m.purity << ',' << m.witness2 << std::endl;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
