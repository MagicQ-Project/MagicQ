// End-to-end circuit -> left-block density matrix on one CPU worker.
// Read the same text fixture as mps_aer.py. Gate parsing is outside the clock.
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <magicq/magicq.hpp>
#include <numeric>
#include <stdexcept>

int main(int argc, char **argv) try {
    using namespace magicq;
    using Clock = std::chrono::steady_clock;
    if (argc != 5 && argc != 7)
        throw std::invalid_argument(
            "usage: magicq_mps_bench gates.txt block_length repeats matrix.bin [cap cutoff]");
    std::ifstream input(argv[1]);
    unsigned n = 0, layers = 0;
    if (!(input >> n >> layers) || !n || !layers)
        throw std::invalid_argument("invalid MPS fixture header");
    Circuit circuit(n);
    std::string gate;
    unsigned site, second;
    double angle;
    while (input >> gate >> site) {
        if (gate == "cx" && input >> second)
            circuit.cnot(site, second);
        else if (gate == "rx" && input >> angle)
            circuit.rx(site, angle);
        else if (gate == "rz" && input >> angle)
            circuit.rz(site, angle);
        else
            throw std::invalid_argument("invalid MPS fixture gate");
    }
    const auto length = std::stoul(argv[2]), repeats = std::stoul(argv[3]);
    const Truncation trunc{argc == 7 ? std::stoul(argv[5]) : 128ul,
                           argc == 7 ? std::stod(argv[6]) : 1e-13};
    if (!length || length > n || !repeats)
        throw std::invalid_argument("invalid block or repeat count");
    std::vector<unsigned> keep(length);
    std::iota(keep.begin(), keep.end(), 0);
    std::cout << std::setprecision(17) << "repeat,seconds,reduction_seconds,purity,peak_bond"
              << (argc == 7 ? ",discarded_weight_sum\n" : "\n");
    for (std::size_t run = 0; run <= repeats; ++run) {
        auto start = Clock::now();
        auto mps = MPS::product(std::string(n, '0'));
        auto info = mps.apply(circuit, trunc);
        auto evolved = Clock::now();
        auto reduced = mps.reduced(keep);
        auto end = Clock::now();
        if (!run) {
            std::ofstream out(argv[4], std::ios::binary);
            for (auto z : reduced.elements()) {
                double pair[] = {z.real(), z.imag()};
                out.write(reinterpret_cast<char *>(pair), sizeof(pair));
            }
            if (!out)
                throw std::runtime_error("matrix output failed");
        } else {
            std::cout << run << ',' << std::chrono::duration<double>(end - start).count() << ','
                      << std::chrono::duration<double>(end - evolved).count() << ',' << reduced.purity()
                      << ',' << info.largest_bond;
            if (argc == 7)
                std::cout << ',' << info.discarded_weight_sum;
            std::cout << '\n';
        }
    }
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
