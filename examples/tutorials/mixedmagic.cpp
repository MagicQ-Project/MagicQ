#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <magicq/magicq.hpp>

int main() {
    using namespace magicq;
    State t = State::plus(1);
    Circuit(1).t(0).apply(t);
    std::cout << std::fixed << std::setprecision(4)
              << "p       log2 RoM  formula  W2\n";
    for (double p : {0.0, 0.1, 0.2, 0.3, 0.5}) {
        Density rho = Density::pure(t);
        rho.depolarize(0, p);
        const double formula =
            std::log2(std::max(1.0, std::sqrt(2.0) * (1 - p)));
        std::cout << p << "  " << std::log2(robustness(rho)) << "    "
                  << formula << "   " << moments(rho).witness2 << '\n';
    }
}
