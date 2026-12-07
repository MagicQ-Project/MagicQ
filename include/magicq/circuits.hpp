#pragma once

#include "types.hpp"

namespace magicq {
// Qubit 0 is the least significant bit. Matrices at the public boundary are row-major.
class Gate {
  public:
    Gate(std::vector<unsigned> sites, Amplitudes row_major);
    const std::vector<unsigned> &sites() const {
        return sites_;
    }
    const Amplitudes &matrix() const {
        return matrix_;
    }

  private:
    std::vector<unsigned> sites_;
    Amplitudes matrix_;
};
class State;
class Density;
class PauliDensity;

class Circuit {
  public:
    explicit Circuit(unsigned qubits);
    unsigned qubits() const {
        return n_;
    }
    const std::vector<Gate> &gates() const {
        return gates_;
    }
    Circuit &add(Gate gate);
    Circuit &h(unsigned q);
    Circuit &x(unsigned q);
    Circuit &y(unsigned q);
    Circuit &z(unsigned q);
    Circuit &s(unsigned q);
    Circuit &t(unsigned q);
    Circuit &rx(unsigned q, double angle);
    Circuit &ry(unsigned q, double angle);
    Circuit &rz(unsigned q, double angle);
    Circuit &cnot(unsigned control, unsigned target);
    Circuit &cz(unsigned a, unsigned b);
    Circuit &swap(unsigned a, unsigned b);
    Circuit adjoint() const;
    void apply(State &state) const;
    void apply(Density &state) const;
    void apply(PauliDensity &state) const;

  private:
    unsigned n_;
    std::vector<Gate> gates_;
};
Circuit xxz_step(unsigned sites, double dt, double delta = 1.0, double exchange = 1.0);
} // namespace magicq
