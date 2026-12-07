#pragma once

#include "circuits.hpp"
#include <array>
#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <utility>

namespace magicq {
// Two-copy Haar twirl of the two-site left-edge swap in the Heisenberg picture.
class EdgeReplica {
  public:
    EdgeReplica(unsigned sites, unsigned max_bond);
    // Drop individual Schmidt weights at or below this fraction of their sum.
    EdgeReplica(unsigned sites, unsigned max_bond, double relative_weight_floor);
    ~EdgeReplica();
    EdgeReplica(EdgeReplica &&) noexcept;
    EdgeReplica &operator=(EdgeReplica &&) noexcept;
    void twirl(unsigned i, unsigned j);
    // P_A and P_A - P_A,Q for a computational basis product rotated about Y.
    std::pair<double, double> purities(const std::string &bits, double theta) const;
    double largest_discarded_fraction() const;
    unsigned largest_bond() const; // includes the initial six-dimensional boundary representation

  private:
    struct Impl;
    std::unique_ptr<Impl> data_;
};
struct GaussianMoment {
    double mean;
    double standard_error;
};
// exp(-M2) of the even ground state of the periodic ferromagnetic Ising chain.
GaussianMoment ising_ring_moment(unsigned sites, double field_over_exchange, std::size_t shots,
                                 std::uint64_t seed);
Gate haar_charge_gate(unsigned first, unsigned second, std::mt19937_64 &random);
// Infinite chain of independent Haar qubits. Four-replica contraction, 0..3 brickwork sublayers.
std::array<double, 4> annealed_brickwork_onset();
struct ChargeKernelMoment {
    unsigned periods;
    double variance, fourth, mass;
};
// Exact fourth moment of the Haar-gate-averaged charge profile for independent Haar spins.
std::vector<ChargeKernelMoment> diffusive_charge_kernel(unsigned even_sites, unsigned periods);
} // namespace magicq
