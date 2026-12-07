// Exact prefix Pauli moments of a genuinely mixed circuit. The output is checked against
// a direct four-qubit reduced density matrix before the timed contractions.
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <magicq/magicq.hpp>
#include <numeric>
#include <stdexcept>

int main(int argc, char **argv) try {
    using namespace magicq;
    if (argc != 4)
        throw std::invalid_argument("usage: mixed_prefix_bench sites pure_bond_cap repeats");
    const unsigned n = std::stoul(argv[1]), cap = std::stoul(argv[2]), rounds = std::stoul(argv[3]);
    if (n < 4 || n > 100 || cap < 2 || cap > 7 || !rounds)
        throw std::invalid_argument("use 4..100 sites, cap 2..7 and positive repeats");
    auto mps = MPS::product(std::string(n, '0'));
    Circuit circuit(n);
    for (unsigned layer = 0; layer < 7; ++layer) {
        for (unsigned q = 0; q < n; ++q)
            circuit.rx(q, 1.3 * std::cos(.31 * q + .77 * layer)).rz(q, .7 + .09 * q);
        for (unsigned q = layer % 2; q + 1 < n; q += 2)
            circuit.cnot(q, q + 1);
    }
    mps.apply(circuit, {cap, 1e-13});
    auto mpo = MPO::pure(mps);
    auto rho = mps.reduced({0, 1, 2, 3});
    for (unsigned q = 0; q < n; ++q) {
        mpo.depolarize(q, .0625);
        if (q < 4)
            rho.depolarize(q, .0625);
    }
    const auto check = moments(rho);
    std::cout << std::setprecision(17)
              << "n,pure_cap,peak_mpo_bond,repeat,seconds,full_purity,full_w2_bits,block4_error\n";
    std::size_t peak = 1;
    for (const auto &site : mpo.tensors())
        peak = std::max(peak, site.right);
    for (unsigned k = 0; k <= rounds; ++k) {
        const auto start = std::chrono::steady_clock::now();
        const auto out = mpo.prefix_moments(n, 7000000);
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        const double err = std::abs(out[3].witness2 - check.witness2);
        if (err > 2e-10 || !(out.back().purity > 0 && out.back().purity < 1.))
            throw std::runtime_error("independent prefix or mixed-state check failed");
        if (k)
            std::cout << n << ',' << cap << ',' << peak << ',' << k << ',' << sec << ','
                      << out.back().purity << ',' << out.back().witness2 << ',' << err << '\n';
    }
} catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
}
