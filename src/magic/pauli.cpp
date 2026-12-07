#include "pauli_transform.hpp"

namespace magicq {
using namespace detail;

void pauli_blocks(const State &s, const PauliBlock &fn) {
    visit(s, 0, dim(s.qubits()), fn);
}
void pauli_blocks(const Density &s, const PauliBlock &fn) {
    visit(s, 0, s.dimension(), fn);
}
double pauli_expectation(const State &s, std::size_t x, std::size_t z) {
    return expect(s, x, z);
}
double pauli_expectation(const Density &s, std::size_t x, std::size_t z) {
    return expect(s, x, z);
}
} // namespace magicq
