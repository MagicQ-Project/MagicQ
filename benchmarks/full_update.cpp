#include <chrono>
#include <iomanip>
#include <iostream>
#include <magicq/full_update.hpp>
#include <random>
using namespace magicq;
int main(int argc, char **argv) {
    if (argc != 4 && argc != 5)
        return 2;
    unsigned n = std::stoul(argv[1]), cap = std::stoul(argv[2]), sweeps = std::stoul(argv[3]);
    if (n < 2 || n > 32)
        return 2;
    std::mt19937_64 gen(891);
    auto draw = [&]() { return double(gen() >> 11) * 0x1p-53 - 0.5; };
    std::vector<PepsTensor> tensors;
    for (unsigned i = 0; i < n * n; i++) {
        auto y = i / n, x = i % n;
        PepsTensor a{1u + (y > 0), 1u + (x > 0), 1u + (y + 1 < n), 1u + (x + 1 < n), 2, {}};
        if (argc == 5)
            a.up = a.down = a.left = a.right = 2;
        a.data.resize(a.up * a.left * a.down * a.right * 2);
        for (auto &z : a.data) {
            double r = draw();
            z = Complex(r, draw());
        }
        tensors.push_back(std::move(a));
    }
    if (argc == 5) {
        if (cap != 2)
            return 2;
        unsigned padding = std::stoul(argv[4]);
        UnitCellIPEPS cell(n, n, std::move(tensors));
        auto t = std::chrono::steady_clock::now();
        auto out = full_update_cell(cell, 0, 1, .25, padding, 1., sweeps);
        auto sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
        std::cout << std::setprecision(15)
                  << "side,cap,padding,iterations,converged,initial_error,final_error,seconds\n"
                  << n << ',' << cap << ',' << padding << ',' << out.iterations << ',' << out.converged
                  << ',' << out.initial_error << ',' << out.final_error << ',' << sec << std::endl;
        return !(out.final_error <= out.initial_error);
    }
    PEPS p(n, n, std::move(tensors));
    auto k = n * (n / 2) + n / 2 - 1;
    auto t = std::chrono::steady_clock::now();
    auto out = full_update(p, k, k + 1, .25, cap, 1., sweeps);
    auto sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
    std::cout << std::setprecision(15)
              << "side,cap,iterations,converged,initial_error,final_error,seconds\n"
              << n << ',' << cap << ',' << out.iterations << ',' << out.converged << ','
              << out.initial_error << ',' << out.final_error << ',' << sec << std::endl;
    return !(out.final_error <= out.initial_error);
}
