#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <magicq/magicq.hpp>
using namespace magicq;
int main(int argc, char **argv) {
    if (argc != 6)
        return 2;
    unsigned n = std::stoul(argv[1]), d = std::stoul(argv[2]), steps = std::stoul(argv[3]),
             chi = std::stoul(argv[4]);
    std::string bits(n * n, '0');
    for (unsigned i = 0; i < n * n; i++)
        bits[i] += (i / n + i % n) % 2;
    auto a = tebd_2d(PEPS::product(n, n, bits), .05, steps, d);
    std::ofstream out(argv[5], std::ios::binary);
    for (auto &t : a.state.tensors()) {
        uint64_t shape[] = {t.up, t.left, t.down, t.right, 2};
        out.write(reinterpret_cast<const char *>(shape), sizeof(shape));
        out.write(reinterpret_cast<const char *>(t.data.data()), sizeof(Complex) * t.data.size());
    }
    out.close();
    if (!out)
        return 1;
    std::string word(n * n, 'I');
    word[(n + 1) * (n / 2)] = 'Z';
    std::cout << "side,d,steps,chi,rep,z,seconds\n" << std::setprecision(16);
    for (int k = 0; k < 4; k++) {
        auto start = std::chrono::steady_clock::now();
        auto z = a.state.boundary_pauli(word, chi, 1.e-12);
        auto elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        std::cout << n << ',' << d << ',' << steps << ',' << chi << ',' << k << ',' << z.value.real()
                  << ',' << elapsed << std::endl;
    }
}
