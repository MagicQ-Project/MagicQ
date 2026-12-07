#include <cmath>
#include <iostream>
#include <magicq/magicq.hpp>
#include <vector>

int main() {
    using namespace magicq;
    const double p = 0.2, a = std::sqrt(1 - p), b = std::sqrt(p);
    // Bit flip: K0 = sqrt(1-p) I, K1 = sqrt(p) X. Each operator is row-major.
    const std::vector<Amplitudes> flip = {{a, 0, 0, a}, {0, b, b, 0}};

    State bell = State::zero(2);
    Circuit(2).h(0).cnot(0, 1).apply(bell);

    Density dense = Density::pure(bell);
    dense.apply_kraus({1}, flip); // dense: a list of one or two sites

    MPO chain = MPO::pure(MPS::from_state(bell));
    chain.apply_kraus(1, flip); // MPO: exactly one site
    Density from_chain = chain.reduced({0, 1});

    std::cout << "ZZ: dense " << pauli_expectation(dense, 0, 3) << ", MPO "
              << pauli_expectation(from_chain, 0, 3) << '\n'
              << "XX: dense " << pauli_expectation(dense, 3, 0) << ", MPO "
              << pauli_expectation(from_chain, 3, 0) << '\n'
              << "purity: dense " << dense.purity() << ", MPO " << chain.replica_moments().purity
              << '\n';

    // Dense two-site channel: with probability p, flip both qubits together.
    const std::vector<Amplitudes> pair_flip = {{a, 0, 0, 0, 0, a, 0, 0, 0, 0, a, 0, 0, 0, 0, a},
                                               {0, 0, 0, b, 0, 0, b, 0, 0, b, 0, 0, b, 0, 0, 0}};
    Density both = Density::pure(bell);
    both.apply_kraus({0, 1}, pair_flip);
    std::cout << "purity after the joint flip: " << both.purity() << '\n';
}
