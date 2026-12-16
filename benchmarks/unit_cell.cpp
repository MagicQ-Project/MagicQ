#include <chrono>
#include <iomanip>
#include <iostream>
#include <magicq/unit_cell.hpp>
#include <random>
using namespace magicq;
int main(int argc, char **argv) {
    if (argc != 6)
        return 2;
    unsigned rows = std::stoul(argv[1]), cols = std::stoul(argv[2]), d = std::stoul(argv[3]),
             chi = std::stoul(argv[4]), iters = std::stoul(argv[5]);
    if (!rows || !cols || rows > 64 || cols > 64 || d < 1 || d > 4)
        return 2;
    std::mt19937_64 rng(75);
    auto draw = [&] { return double(rng() >> 11) * 0x1p-52 - 1.; };
    std::vector<PepsTensor> cell;
    for (unsigned i = 0; i < rows * cols; ++i) {
        PepsTensor t{d, d, d, d, 2, {}};
        for (unsigned k = 0; k < 2 * d * d * d * d; k++) {
            double a = draw(), b = draw();
            t.data.emplace_back(a, b);
        }
        cell.push_back(std::move(t));
    }
    UnitCellIPEPS p(rows, cols, std::move(cell));
    auto t = std::chrono::steady_clock::now();
    auto a = p.observe(0, 0, chi, iters, 1e-7);
    std::cout << std::setprecision(16)
              << "rows,cols,d,chi,radius,bond,residual,converged,loss,x,y,z,seconds\n"
              << rows << ',' << cols << ',' << d << ',' << chi << ',' << a.iterations << ','
              << a.largest_bond << ',' << a.residual << ',' << a.converged << ','
              << a.discarded_weight_sum << ',' << a.x << ',' << a.y << ',' << a.z << ','
              << std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count()
              << std::endl;
}
