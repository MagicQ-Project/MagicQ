#include <cmath>
#include <iostream>
#include <magicq/magicq.hpp>
#include <numeric>
#include <stdexcept>

namespace {
using namespace magicq;
void close(double a, double b, double tol) {
    if (!std::isfinite(a) || std::abs(a - b) > tol)
        throw std::runtime_error("sampled mixed witness disagrees with its reference");
}
void check(const MPO &mpo, unsigned length, const Density &rho) {
    const auto exact = moments(rho);
    const auto x = mpo.sample_witness2(8192, 417, length);
    const auto again = mpo.sample_witness2(8192, 417, length);
    close(x.witness_bits, again.witness_bits, 0.);
    close(x.log2_purity, std::log2(exact.purity), 2e-11);
    close(x.witness_bits, exact.witness2, 6. * x.standard_error_bits + 2e-9);
    if (x.samples != 8192 || !(x.lower_95_bits <= exact.witness2 + 2e-10 &&
                               x.upper_95_bits >= exact.witness2 - 2e-10) ||
        x.lower_95_bits > x.witness_bits + 1e-12 || x.upper_95_bits < x.witness_bits - 1e-12)
        throw std::runtime_error("invalid mixed-witness uncertainty interval");
}
} // namespace
int main() try {
    using namespace magicq;
    Circuit circuit(5);
    circuit.h(0).t(0).h(2).rx(1, .617).cnot(0, 3).cnot(2, 4).rz(3, .61).rx(4, -.37);
    auto psi = MPS::product("00000");
    psi.apply(circuit, {0, 0});
    auto mpo = MPO::pure(psi);
    auto reference = Density::pure(psi.state());
    for (unsigned q = 0; q < 5; ++q) {
        mpo.depolarize(q, .09 + .011 * q);
        reference.depolarize(q, .09 + .011 * q);
    }
    check(mpo, 0, reference);
    check(mpo, 3, reference.reduced({0, 1, 2}));
    auto gauged = mpo.tensors();
    for (std::size_t r = 0; r < gauged[1].right; ++r) {
        const auto z = std::polar(1. + r, .17 + .23 * r);
        for (std::size_t i = r; i < gauged[1].data.size(); i += gauged[1].right)
            gauged[1].data[i] *= z;
        for (std::size_t i = 0; i < 4 * gauged[2].right; ++i)
            gauged[2].data[r * 4 * gauged[2].right + i] /= z;
    }
    check(MPO::from_verified_tensors(gauged), 2, reference.reduced({0, 1}));
    const auto maximally = MPO::product(std::vector<Density>(1200, Density::maximally_mixed(1)));
    auto flat = maximally.sample_witness2(2, 1);
    close(flat.log2_purity, -1200., 1e-11);
    close(flat.log2_mean_pauli_sq, 0., 1e-11);
    close(flat.witness_bits, -2400., 1e-10);
    close(flat.lower_95_bits, flat.upper_95_bits, 1e-10);
    const auto pure = MPO::product(std::vector<Density>(1200, Density::pure(State::plus(1))));
    close(pure.sample_witness2(2, 1).witness_bits, 0., 2e-9);
    for (auto bad : {std::pair<unsigned,unsigned>{1, 0}, {2, 6}}) {
        try {
            (void)mpo.sample_witness2(bad.first, 0, bad.second);
        } catch (const std::invalid_argument &) {
            continue;
        }
        throw std::runtime_error("bad sampling parameters were accepted");
    }
    std::cout << "Verified normalized Pauli sampling for full, reduced, gauged and 1200-site MPOs.\n";
} catch (const std::exception &err) {
    std::cerr << err.what() << '\n';
    return 1;
}
