#include <chrono>
#include <iostream>
#include <magicq/magicq.hpp>
using namespace magicq;
int main() {
    std::cout << "side,parity,seconds\n";
    for (unsigned n : {8u, 16u, 32u}) {
        std::vector<PepsTensor> t;
        std::vector<std::vector<int>> down, right;
        for (unsigned i = 0; i < n * n; i++) {
            PepsTensor a{
                1u + (i >= n), 1u + (i % n > 0), 1u + (i / n + 1 < n), 1u + (i % n + 1 < n), 2, {}};
            for (int u = 0; u < int(a.up); u++)
                for (int l = 0; l < int(a.left); l++)
                    for (int d = 0; d < int(a.down); d++)
                        for (int r = 0; r < int(a.right); r++)
                            for (int s = 0; s < 2; s++)
                                a.data.emplace_back(d + r + s - u - l == int(i == 0) ? 1. : 0.);
            down.emplace_back(a.down, 0);
            right.emplace_back(a.right, 0);
            down.back().back() = a.down - 1;
            right.back().back() = a.right - 1;
            t.push_back(std::move(a));
        }
        PEPS p(n, n, std::move(t));
        auto start = std::chrono::steady_clock::now();
        auto parity = p.boundary_u1(std::string(n * n, 'Z'), down, right);
        std::cout << n << ',' << parity << ','
                  << std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count()
                  << std::endl;
        if (!(std::abs(parity + 1.) < 1e-10))
            return 1;
    }
}
