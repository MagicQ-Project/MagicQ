#include <chrono>
#include <iomanip>
#include <iostream>
#include <magicq/magicq.hpp>
using namespace magicq;
int main(int argc, char **argv) {
    if (argc != 4)
        return 2;
    unsigned n = std::stoul(argv[1]), cap = std::stoul(argv[2]), steps = std::stoul(argv[3]);
    std::cout << std::setprecision(15);
    auto t = std::chrono::steady_clock::now();
    auto seconds = [&]() {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
    };
    if (!n) {
        auto a = IPEPS::ising(.43, .005).ctmrg(cap, steps, 1e-10);
        std::cout << "chi,kept,iterations,converged,residual,x,z,seconds\n"
                  << cap << ',' << a.kept << ',' << a.iterations << ',' << a.converged << ','
                  << a.residual << ',' << a.x << ',' << a.z << ',' << seconds() << std::endl;
    } else {
        std::string bits(n * n, '0');
        for (unsigned i = 0; i < n * n; i++)
            bits[i] += (i / n + i % n) % 2;
        auto a = tebd_2d(PEPS::product(n, n, bits), .05, steps, cap);
        auto evo = seconds();
        std::string w(n * n, 'I');
        w[n * (n / 2) + n / 2] = 'Z';
        auto est = a.state.boundary_pauli(w, 8);
        std::cout << "side,cap,steps,bond,evolution_s,contraction_s,loss,central_z,boundary_loss\n"
                  << n << ',' << cap << ',' << steps << ',' << a.largest_bond << ',' << evo << ','
                  << seconds() - evo << ',' << a.discarded_weight_sum << ',' << est.value.real() << ','
                  << est.discarded_weight_sum << std::endl;
    }
}
