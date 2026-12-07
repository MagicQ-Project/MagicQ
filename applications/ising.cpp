// Liu and Clark, doi:10.1103/PhysRevB.111.085144, Fig. 5(a). The quantity
// matches their periodic ground-state SRE; the determinant sampler is independent.
#include <cmath>
#include <iomanip>
#include <iostream>
#include <magicq/models.hpp>
int main(int argc, char **argv) try {
    if (argc != 5)
        throw std::invalid_argument("usage: magicq_ising sites h_over_J shots seed");
    unsigned n = std::stoul(argv[1]);
    double h = std::stod(argv[2]);
    auto shots = std::stoull(argv[3]), seed = std::stoull(argv[4]);
    auto x = magicq::ising_ring_moment(n, h, shots, seed);
    std::cout << "n,h,shots,seed,moment,moment_se,density_nats,density_se\n"
              << std::setprecision(15) << n << ',' << h << ',' << shots << ',' << seed << ',' << x.mean
              << ',' << x.standard_error << ',' << -std::log(x.mean) / n << ','
              << x.standard_error / (n * x.mean) << '\n';
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
