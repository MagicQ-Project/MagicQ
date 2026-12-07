#include <cmath>
#include <iostream>
#include <magicq/magicq.hpp>

void show(const char *name, const magicq::Density &rho) {
    using magicq::pauli_expectation;
    std::cout << name << "  X=" << pauli_expectation(rho, 1, 0)
              << "  Y=" << pauli_expectation(rho, 1, 1)
              << "  Z=" << pauli_expectation(rho, 0, 1)
              << "  purity=" << rho.purity() << '\n';
}

int main() {
    using namespace magicq;
    State t = State::plus(1);
    Circuit(1).t(0).apply(t);           // Bloch vector (1, 1, 0)/sqrt(2)
    const Density clean = Density::pure(t);
    const double p = 0.2;

    Density a = clean, b = clean, c = clean, d = clean;
    a.depolarize(0, p);
    b.dephase(0, p);
    c.amplitude_damp(0, p);
    const double k0 = std::sqrt(1 - p), k1 = std::sqrt(p);
    d.apply_kraus({0}, {{k0, 0, 0, k0}, {0, k1, k1, 0}});  // bit flip

    show("clean      ", clean);
    show("depolarize ", a);
    show("dephase    ", b);
    show("damp       ", c);
    show("bit flip   ", d);
}
