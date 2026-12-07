#pragma once

#include "circuits.hpp"
#include <cstdint>

namespace magicq {
class State {
  public:
    explicit State(Amplitudes normalized_amplitudes);
    static State zero(unsigned n);
    static State basis(unsigned n, std::size_t index);
    static State plus(unsigned n);
    unsigned qubits() const {
        return n_;
    }
    const Amplitudes &amplitudes() const {
        return a_;
    }
    double probability(std::size_t index) const;
    std::vector<std::size_t> sample_basis(std::size_t shots, std::uint64_t seed) const;
    void apply(const Gate &g);

  private:
    unsigned n_;
    Amplitudes a_;
};

class Density {
  public:
    static Density from_matrix(unsigned n, Amplitudes row_major);
    static Density pure(const State &psi);
    static Density maximally_mixed(unsigned n);
    static Density mixture(const std::vector<double> &probabilities, const std::vector<State> &states);
    unsigned qubits() const {
        return n_;
    }
    std::size_t dimension() const;
    const Amplitudes &elements() const {
        return a_;
    }
    double probability(std::size_t index) const;
    std::vector<std::size_t> sample_basis(std::size_t shots, std::uint64_t seed) const;
    double purity() const;
    double von_neumann_entropy() const; // bits
    Density reduced(const std::vector<unsigned> &keep) const;
    void apply(const Gate &g);
    void depolarize(unsigned q, double p);
    void dephase(unsigned q, double p);
    void amplitude_damp(unsigned q, double p);
    void apply_kraus(const std::vector<unsigned> &sites, const std::vector<Amplitudes> &operators);

  private:
    friend class MPS; // ordered prefixes use a positive Gram matrix by construction
    Density(unsigned n, Amplitudes values);
    unsigned n_;
    Amplitudes a_;
};

// H is Hermitian, row-major. Time uses hbar=1.
State evolve_exact(const State &psi, const Amplitudes &hamiltonian, double time);
Density gibbs(unsigned n, const Amplitudes &hamiltonian, double beta);
Amplitudes xxz_hamiltonian(unsigned n, double delta = 1.0, double exchange = 1.0);

// A mixed state in its real Pauli coefficients tr(rho P). Site zero is the
// least significant base-four digit in the order I, X, Y, Z. Storage is 4^n doubles.
class PauliDensity {
  public:
    static PauliDensity zero(unsigned qubits);
    static PauliDensity from_density(const Density &);
    unsigned qubits() const {
        return n_;
    }
    const std::vector<double> &coefficients() const {
        return coeff_;
    }
    double coefficient(std::size_t x, std::size_t z) const;
    void depolarize(unsigned site, double probability);
    // Conjugate by the gate, then depolarize each of its sites independently.
    void apply(const Gate &gate, double local_depolarization = 0.);

  private:
    PauliDensity(unsigned n, std::vector<double> coefficients);
    unsigned n_;
    std::vector<double> coeff_;
};
} // namespace magicq
