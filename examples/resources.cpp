#include <cmath>
#include <iostream>
#include <magicq/magicq.hpp>
int main() {
    using namespace magicq;
    auto t = State::plus(1);
    Circuit(1).t(0).apply(t);
    auto m = MPS::from_state(t);
    auto raw = m.bell_magic(2000, 31);
    std::cout << "raw Bell magic " << raw.value << " +/- " << raw.standard_error << '\n';
    auto orders = renyi_entropies(t, {0.5, 1, 2, 3});
    std::cout << "M(1/2), M1, M2, M3:";
    for (auto value : orders)
        std::cout << ' ' << value;
    std::cout << " bits\n";
    // Projector onto the qutrit strange state (|1> - |2>)/sqrt(2).
    Amplitudes strange = {0, 0, 0, 0, .5, -.5, 0, -.5, .5};
    std::cout << "qutrit mana " << mana_qutrit(strange) << " expected " << std::log2(5. / 3)
              << " bits\n";
}
