#include <chrono>
#include <iomanip>
#include <iostream>
#include <magicq/magicq.hpp>
using namespace magicq;
int main(int argc, char **argv) {
    if (argc != 5)
        return 2;
    unsigned n = std::stoul(argv[1]), steps = std::stoul(argv[2]), cap = std::stoul(argv[3]),
             reps = std::stoul(argv[4]);
    std::string bits(n, '0');
    for (unsigned i = 1; i < n; i += 2)
        bits[i] = '1';
    std::cout << "n,steps,cap,rep,seconds,peak,sector,parts,loss,sz,adjacent_sz\n"
              << std::setprecision(15);
    for (unsigned k = 0; k <= reps; k++) {
        auto start = std::chrono::steady_clock::now();
        auto a = tebd_u1(bits, .125, steps, 1., 1., {cap, 1e-12});
        double elapsed =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        auto z = [&](unsigned i) { return a.state.reduced({i}).probability(0) - .5; };
        std::cout << n << ',' << steps << ',' << cap << ',' << k << ',' << elapsed << ','
                  << a.largest_bond << ',' << a.largest_sector << ',' << a.max_sectors << ','
                  << a.discarded_weight_sum << ',' << z(n / 2) << ',' << z(n / 2 - 1) << std::endl;
    }
}
