#include <cmath>
#include <iomanip>
#include <iostream>
#include <magicq/magicq.hpp>

int main() {
    using namespace magicq;
    // Strange qutrit of Veitch et al., doi:10.1088/1367-2630/16/1/013009.
    const double a = 1 / std::sqrt(2.);
    const Amplitudes strange{0, a, -a};
    Amplitudes two_copies(9), noisy(9);
    for (std::size_t j = 0; j < 3; ++j)
        for (std::size_t k = 0; k < 3; ++k) {
            two_copies[3 * j + k] = strange[j] * strange[k];
            noisy[3 * j + k] = .75 * strange[j] * std::conj(strange[k]) + (j == k ? .25 / 3 : 0.);
        }
    std::cout << std::fixed << std::setprecision(6)
              << "one Strange qutrit: " << mana_qutrit_state(strange) << " bits\n"
              << "two independent copies: " << mana_qutrit_state(two_copies) << " bits\n"
              << "one qutrit, 25% white noise: " << mana_qutrit(noisy) << " bits\n";
}
