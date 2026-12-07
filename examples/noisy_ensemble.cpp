#include <iomanip>
#include <iostream>
#include <magicq/magicq.hpp>
#include <string>
#include <vector>

int main() {
    using namespace magicq;
    constexpr unsigned n = 12;
    const double p = 0.2, pi = 3.14159265358979323846;

    Circuit encode(n);
    for (unsigned q = 0; q + 1 < n; ++q)
        encode.cnot(q, q + 1);

    // One pure member per Pauli error on the T|+> qubit, each encoded afterwards.
    std::vector<MPS> members;
    for (char error : std::string("IXYZ")) {
        Circuit prepare(n);
        prepare.h(0).t(0);
        if (error == 'Z' || error == 'Y')
            prepare.rz(0, pi); // Z up to a global phase
        if (error == 'X' || error == 'Y')
            prepare.x(0); // X after Z is Y up to a global phase
        MPS psi = MPS::product(std::string(n, '0'));
        psi.apply(prepare);
        psi.apply(encode, {4, 1e-13}); // truncating a pure member is always safe
        members.push_back(psi);
    }

    // Depolarizing noise of strength p is exactly this Pauli mixture.
    MPO rho = MPO::mixture({1 - 3 * p / 4, p / 4, p / 4, p / 4}, members);
    Moments m = rho.replica_moments();
    std::cout << std::setprecision(8) << "purity = " << m.purity << "  W2 = " << m.witness2
              << " bits\n";

    Sre2Estimate e = members[0].sample_sre2(4000, 7);
    std::cout << "noiseless member: M2 = " << e.value << " +/- " << e.standard_error
              << " bits, 95% interval [" << e.lower_95 << ", " << e.upper_95 << "]\n";
}
