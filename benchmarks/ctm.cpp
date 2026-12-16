#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <magicq/full_update.hpp>
#include <random>
using namespace magicq;
int main(int argc, char **argv) {
    if (argc != 8)
        return 2;
    unsigned rows = std::stoul(argv[1]), cols = std::stoul(argv[2]), d = std::stoul(argv[3]),
             chi = std::stoul(argv[4]), iters = std::stoul(argv[5]), reps = std::stoul(argv[6]);
    if (!rows || cols < 2 || rows > 16 || cols > 16 || !d || d > 5 || reps > 100)
        return 2;
    std::mt19937_64 gen(75);
    auto draw = [&]() { return double(gen() >> 11) * 0x1p-52 - 1.; };
    std::vector<PepsTensor> sites;
    for (unsigned i = 0; i < rows * cols; i++) {
        PepsTensor t{d, d, d, d, 2, {}};
        for (unsigned k = 0; k < 2 * d * d * d * d; k++) {
            double a = draw(), b = draw();
            t.data.emplace_back(a, b);
        }
        sites.push_back(std::move(t));
    }
    UnitCellIPEPS cell(rows, cols, std::move(sites));
    std::ofstream file(argv[7], std::ios::binary);
    for (auto &a : cell.tensors())
        file.write(reinterpret_cast<const char *>(a.data.data()), a.data.size() * sizeof(Complex));
    file.close();
    if (!file)
        return 1;
    std::cout << std::setprecision(16)
              << "rows,cols,d,chi,iterations,rep,z,seconds,error,solve_gate_seconds,residual,bond,seed,"
                 "correction,als,als_stopped,stable,hermiticity\n";
    using clock = std::chrono::steady_clock;
    for (unsigned k = 0; k <= reps; k++) {
        double tolerance = reps ? 0. : 1e-7;
        auto start = clock::now();
        auto x = cell.ctmrg(0, 0, chi, iters, tolerance);
        auto mid = clock::now();
        auto u = full_update_infinite(cell, 0, 1, .1, chi, iters, tolerance);
        auto end = clock::now();
        std::cout << rows << ',' << cols << ',' << d << ',' << chi << ',' << x.iterations << ',' << k
                  << ',' << x.z << ',' << std::chrono::duration<double>(mid - start).count() << ','
                  << u.final_error << ',' << std::chrono::duration<double>(end - mid).count() << ','
                  << x.residual << ',' << x.largest_bond << ',' << u.initial_error << ','
                  << u.metric_correction << ',' << u.iterations << ',' << u.converged << ','
                  << x.converged << ',' << x.hermiticity_error << std::endl;
        if (!(u.final_error <= u.initial_error + 1e-10 && std::isfinite(x.z)))
            return 1;
    }
}
