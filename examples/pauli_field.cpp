#include <iostream>
#include <magicq/magicq.hpp>

int main() {
    using namespace magicq;
    const double h = 1.0;
    // H = -Z0 Z1 - h (Y0 + Y1). The first letter of each word acts on site 0.
    auto ham = OperatorMPO::pauli_sum({{-1.0, "ZZ"}, {-h, "YI"}, {-h, "IY"}});

    // |+i>|+i>, where |+i> = (|0> + i|1>)/sqrt(2) is the +1 eigenstate of Y.
    State pair({0.5, Complex(0, 0.5), Complex(0, 0.5), -0.5});

    std::cout << "<00|H|00>     = " << ham.expectation(MPS::product("00")).real() << '\n'
              << "<+i+i|H|+i+i> = " << ham.expectation(MPS::from_state(pair)).real() << '\n';
}
