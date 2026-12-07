#include <cmath>
#include <iomanip>
#include <iostream>
#include <magicq/magicq.hpp>
using namespace magicq;
int main(int argc, char **argv) try {
    if (argc != 2)
        throw std::invalid_argument("usage: magicq_classics phase|robustness|copies|mana|bell");
    std::string which = argv[1];
    const double pi = std::acos(-1.);
    std::cout << std::setprecision(15);
    if (which == "phase") {
        // Leone, Oliviero and Hamma, doi:10.1103/PhysRevLett.128.050402.
        std::cout << "phi_pi,one_bit,two_bits,clifford_bits\n";
        for (unsigned i = 0; i <= 40; ++i) {
            double phi = i * pi / 40.;
            auto a = State::plus(1), b = State::plus(2);
            Circuit(1).rz(0, phi).apply(a);
            Circuit(2).rz(0, phi).rz(1, phi).apply(b);
            double two = moments(b).sre2;
            Circuit(2).h(1).cnot(0, 1).apply(b);
            std::cout << i / 40. << ',' << moments(a).sre2 << ',' << two << ',' << moments(b).sre2
                      << '\n';
        }
    } else if (which == "robustness") {
        // Single-qubit noisy T witness: Haug & Tarabunga, arXiv:2504.18098v1, App. C.
        auto a = State::zero(1);
        Circuit(1).h(0).t(0).apply(a);
        std::cout << "p,purity,log_rom,w2_bits\n";
        for (unsigned i = 0; i <= 100; ++i) {
            auto rho = Density::pure(a);
            rho.depolarize(0, i / 100.);
            std::cout << i / 100. << ',' << rho.purity() << ',' << std::log2(robustness(rho)) << ','
                      << moments(rho).witness2 << '\n';
        }
    } else if (which == "copies") {
        // Robustness of magic, Howard & Campbell, doi:10.1103/PhysRevLett.118.090501.
        std::cout << "copies,rom,log_rom\n";
        for (unsigned n = 1; n <= 3; ++n) {
            auto a = State::zero(n);
            Circuit c(n);
            for (unsigned j = 0; j < n; ++j)
                c.h(j).t(j);
            c.apply(a);
            double r = robustness(Density::pure(a));
            std::cout << n << ',' << r << ',' << std::log2(r) << '\n';
        }
    } else if (which == "bell") {
        // Haug & Kim, PRX Quantum 4, 010301, Eq. (5). The resource count
        // is invariant under a subsequent Clifford scrambling circuit.
        constexpr unsigned n = 10;
        std::cout << "n,t_copies,raw_bell,additive_bits,encoded_raw_bell,encoded_additive_bits,"
                     "mps_mc_raw,mps_mc_se,draws,seed\n";
        for (unsigned k = 0; k <= n; ++k) {
            auto state = State::zero(n);
            MPS product = MPS::product(std::string(n, '0'));
            Circuit prepare(n), encode(n);
            for (unsigned q = 0; q < k; ++q)
                prepare.h(q).t(q);
            for (unsigned q = 0; q + 1 < n; ++q)
                encode.h(q).cnot(q, q + 1);
            prepare.apply(state);
            product.apply(prepare);
            auto before = bell_magic(state);
            encode.apply(state);
            auto after = bell_magic(state);
            const unsigned seed = 18401 + k;
            auto mc = product.bell_magic(4096, seed);
            std::cout << n << ',' << k << ',' << before.raw << ',' << before.additive << ','
                      << after.raw << ',' << after.additive << ',' << mc.value << ','
                      << mc.standard_error << ',' << mc.samples << ',' << seed << '\n';
        }
    } else if (which == "mana") {
        // Veitch et al., doi:10.1088/1367-2630/16/1/013009, Strange and Norrell states.
        std::cout << "p,strange_bits,norrell_bits\n";
        for (unsigned i = 0; i <= 100; ++i) {
            double p = i / 100.;
            std::cout << p;
            for (auto v : {std::vector<double>{0, 1, -1}, std::vector<double>{-1, 2, -1}}) {
                double norm = 0;
                for (double x : v)
                    norm += x * x;
                Amplitudes rho(9);
                for (unsigned j = 0; j < 3; ++j)
                    for (unsigned k = 0; k < 3; ++k)
                        rho[3 * j + k] = (1 - p) * v[j] * v[k] / norm + (j == k ? p / 3 : 0);
                std::cout << ',' << mana_qutrit(rho);
            }
            std::cout << '\n';
        }
    } else
        throw std::invalid_argument("unknown study");
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
