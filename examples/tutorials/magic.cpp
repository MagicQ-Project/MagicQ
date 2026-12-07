#include <iostream>
#include <magicq/magicq.hpp>

int main() {
    using namespace magicq;
    State t = State::plus(1);
    Circuit(1).t(0).apply(t);
    std::cout << "T|+>: <I> <X> <Y> <Z> = " << pauli_expectation(t, 0, 0)
              << ' ' << pauli_expectation(t, 1, 0)
              << ' ' << pauli_expectation(t, 1, 1)
              << ' ' << pauli_expectation(t, 0, 1) << '\n';

    State bell = State::zero(2), two = State::plus(2);
    Circuit(2).h(0).cnot(0, 1).apply(bell);
    Circuit(2).t(0).t(1).apply(two);            // T|+> on each qubit
    State mixed_up = two;
    Circuit(2).cnot(0, 1).h(1).apply(mixed_up); // Clifford gates only

    const char *names[] = {"|0>", "|+>", "Bell", "T|+>", "T|+> T|+>",
                           "Clifford on T|+> T|+>"};
    const State states[] = {State::zero(1), State::plus(1), bell, t, two,
                            mixed_up};
    for (int k = 0; k < 6; ++k)
        std::cout << names[k] << ": M2 = " << moments(states[k]).sre2
                  << "  (enumeration "
                  << reference_moments(states[k]).sre2 << ")\n";

    const auto m = renyi_entropies(t, {1, 2, 3});
    std::cout << "T|+>: M1 M2 M3 = " << m[0] << ' ' << m[1] << ' ' << m[2]
              << '\n';
}
