#include <cmath>
#include <iostream>
#include <magicq/magicq.hpp>
#include <vector>

int main() {
    using namespace magicq;
    const unsigned n = 12;
    State t = State::plus(1);
    Circuit(1).t(0).apply(t);
    Density noisy = Density::pure(t);
    noisy.depolarize(0, 0.2);

    std::vector<Density> sites(n, Density::pure(State::zero(1)));
    sites[0] = noisy;                   // noisy T|+>, then eleven |0>
    MPO chain = MPO::product(sites);
    Circuit encode(n);
    for (unsigned q = 0; q + 1 < n; ++q)
        encode.cnot(q, q + 1);
    EvolutionInfo info = chain.apply(encode);

    Moments m = chain.replica_moments();
    std::cout << "largest bond " << info.largest_bond << ", purity "
              << m.purity << ", W2 = " << m.witness2 << " bits\n"
              << "log2 RoM: one noisy qubit "
              << std::log2(robustness(noisy)) << ", sites 0 and 11 "
              << std::log2(robustness(chain.reduced({0, 11}))) << '\n';
}
