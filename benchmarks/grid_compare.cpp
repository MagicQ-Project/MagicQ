#include <chrono>
#include <iomanip>
#include <iostream>
#include <magicq/magicq.hpp>
using namespace magicq;
int main(int argc, char **argv) {
    if (argc != 4)
        return 2;
    unsigned n = std::stoul(argv[1]), cap = std::stoul(argv[2]), steps = std::stoul(argv[3]);
    std::string bits(n * n, '0');
    for (unsigned i = 0; i < n * n; i++)
        bits[i] += (i / n + i % n) % 2;
    std::cout << "side,cap,steps,rep,seconds,bond,real,imag\n" << std::setprecision(15);
    for (unsigned k = 0; k < 4; k++) {
        auto t = std::chrono::steady_clock::now();
        auto a = tebd_2d(PEPS::product(n, n, bits), .05, steps, cap);
        auto elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
        std::cout << n << ',' << cap << ',' << steps << ',' << k << ',' << elapsed << ','
                  << a.largest_bond << ',';
        if (k == 3 && n <= 8) {
            auto z = a.state.amplitude(bits);
            std::cout << z.real() << ',' << z.imag();
        } else
            std::cout << "nan,nan";
        std::cout << std::endl;
    }
}
