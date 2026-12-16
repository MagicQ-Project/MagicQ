#include <chrono>
#include <iomanip>
#include <iostream>
#include <magicq/magicq.hpp>
using namespace magicq;
int main(int argc, char **argv) {
    if (argc != 6)
        return 2;
    std::string method = argv[1];
    unsigned n = std::stoul(argv[2]), cap = std::stoul(argv[3]), steps = std::stoul(argv[4]),
             reps = std::stoul(argv[5]);
    std::string bits(n, '0');
    for (unsigned i = 1; i < n; i += 2)
        bits[i] = '1';
    std::cout << "method,n,cap,count,rep,seconds,energy,bond,sz,residual,loss,converged,actual\n"
              << std::setprecision(15);
    for (unsigned k = 0; k <= reps; k++) {
        auto start = std::chrono::steady_clock::now();
        auto timer = [&]() {
            return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        };
        std::cout << method << ',' << n << ',' << cap << ',' << steps << ',' << k << ',';
        if (method == "dmrg") {
            DmrgOptions o;
            o.sweeps = steps;
            o.truncation = {cap, 1e-12};
            auto g = dmrg_u1(bits, 1., 1., o);
            auto sec = timer();
            size_t b = 0;
            for (auto &x : g.state.tensors())
                b = std::max(b, x.right);
            std::cout << sec << ',' << g.sweep_energies.back() << ',' << b << ','
                      << g.state.reduced({n / 2}).probability(0) - .5 << ',' << g.max_local_residual
                      << ',' << g.last_discarded_weight_sum << ',' << g.sweep_converged << ','
                      << g.sweep_energies.size() << std::endl;
        } else {
            TdvpOptions o;
            o.truncation = {cap, 1e-12};
            auto g = tdvp_u1(bits, .1, steps, 1., 1., o);
            auto sec = timer();
            std::cout << sec << ',' << g.energies.back() << ',' << g.largest_bond << ','
                      << g.state.reduced({n / 2}).probability(0) - .5 << ','
                      << g.energies.back() - g.energies.front() << ',' << g.discarded_weight_sum << ",,"
                      << steps << std::endl;
        }
    }
}
