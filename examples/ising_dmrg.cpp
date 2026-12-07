#include <iostream>
#include <magicq/magicq.hpp>
#include <string>
#include <vector>

int main() {
    using namespace magicq;
    const unsigned n = 8;
    const double h = 1.0;
    std::vector<PauliTerm> terms; // H = -sum Z Z - h sum Y
    for (unsigned q = 0; q + 1 < n; ++q) {
        std::string word(n, 'I');
        word[q] = word[q + 1] = 'Z';
        terms.push_back({-1.0, word});
    }
    for (unsigned q = 0; q < n; ++q) {
        std::string word(n, 'I');
        word[q] = 'Y';
        terms.push_back({-h, word});
    }
    auto ham = OperatorMPO::pauli_sum(terms);

    DmrgOptions options;              // 6 sweeps, Krylov 24, tolerance 1e-9
    options.truncation = {16, 1e-12}; // bond cap 16
    auto ground = dmrg(ham, MPS::product(std::string(n, '0')), options);

    std::cout.precision(10);
    for (double e : ground.sweep_energies)
        std::cout << "sweep energy " << e << '\n';
    std::cout << "residual " << ground.max_local_residual << "  discarded "
              << ground.last_discarded_weight_sum << '\n'
              << "<Y> on site 3 = " << pauli_expectation(ground.state.reduced({3}), 1, 1) << '\n';
}
