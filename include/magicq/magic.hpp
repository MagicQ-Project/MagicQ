#pragma once

#include "states.hpp"
#include <functional>
#include <optional>

namespace magicq {
struct Moments {
    double purity;
    double fourth_moment;              // 2^-N sum_P tr(rho P)^4
    double sre2;                       // pure SRE or purity-corrected mixed diagnostic, in bits
    double witness2;                   // W2 = sre2 - 2 S2(rho), in bits
    // Both spectra are absent for MPO contractions and subsystem results.
    std::vector<double> weight_fourth; // normalized fourth-moment contributions by Pauli weight
    std::vector<double> weight_second; // normalized purity contributions by Pauli weight
};
using PauliBlock = std::function<void(std::size_t x, const std::vector<double> &signed_expectations)>;
void pauli_blocks(const State &, const PauliBlock &);
void pauli_blocks(const Density &, const PauliBlock &);
Moments moments(const State &, unsigned threads = 1);
Moments moments(const Density &, unsigned threads = 1);
// Each mask selects its set bits, starting with qubit 0 at the least significant bit.
// Bin S stores the unnormalized sums of r_P^2 and r_P^4 over strings supported
// on exactly S. These are sufficient for every reduced state at each terminal
// noise setting. No amplitudes or pointers to the input are retained.
struct SupportMoments {
    struct Bin {
        double second = 0;
        double fourth = 0;
    };
    std::vector<Bin> bins;
    unsigned qubits() const;
    // All 2^n subsystems, including the empty mask, in increasing mask order.
    // Supply an empty vector for no noise, or one final depolarization probability per site.
    std::vector<Moments> moments(const std::vector<double> &probabilities = {}) const;
    // Query only one mask using the same noise convention. For k selected sites
    // the tree reduction takes O(n + 2^k) time and O(k) auxiliary space.
    Moments region(std::size_t mask, const std::vector<double> &probabilities = {}) const;
};

// max_elements bounds both the number of masks and the aggregate number of
// support bins across workers. The worker count is reduced to meet this limit.
inline constexpr std::size_t default_support_limit = std::size_t{1} << 22;
SupportMoments support_moments(const State &, unsigned threads = 1,
                               std::size_t max_elements = default_support_limit);
SupportMoments support_moments(const Density &, unsigned threads = 1,
                               std::size_t max_elements = default_support_limit);
std::vector<Moments> subsystem_moments(const State &, unsigned threads = 1,
                                       std::size_t max_elements = default_support_limit);
std::vector<Moments> subsystem_moments(const Density &, unsigned threads = 1,
                                       std::size_t max_elements = default_support_limit);
// Apply independent local depolarization with the same probability p on every qubit,
// after all gates. The input must include both spectra from a dense moment calculation.
Moments terminal_depolarization(const Moments &, double p);
// Scalar 2^-N sum_P tr(rho P)^4. Use this when no weight spectrum is needed.
// An explicit thread count of zero respects the available CPU allocation.
double fourth_moment(const State &, unsigned threads = 1);
double fourth_moment(const Density &, unsigned threads = 1);
Moments reference_moments(const State &);
Moments reference_moments(const Density &);
double pauli_expectation(const State &, std::size_t x, std::size_t z);
double pauli_expectation(const Density &, std::size_t x, std::size_t z);
struct BellMagic {
    double raw;      // twice the probability of anticommuting Bell differences
    double additive; // -log2(1-raw), computed from the commuting bias directly
};
// Exact pure-state Bell magic. Two arrays of 4^n doubles plus O(2^n) workspace.
BellMagic bell_magic(const State &, std::size_t max_paulis = std::size_t{1} << 24);
// Pure-state stabilizer Rényi entropies in bits from the Pauli expectations.
// For the entanglement across a cut of a pure state, use the reduced state's entropy.
std::vector<double> renyi_entropies(const State &, const std::vector<double> &orders,
                                    double zero_tolerance = -1);
struct MixedWitness {
    double order, corrected_sre, witness;   // bits, positive witness certifies magic
    std::optional<double> filtered_witness; // undefined for the maximally mixed state
};

struct MixedBellMagic {
    BellMagic bell;       // uncorrected two-copy statistic B and -log2(1-B)
    BellMagic corrected;  // B_m and B_{a,m}, Haug and Kim, Eqs. (8) and (9)
    double purity;
};
// Purity-corrected Bell magic vanishes on normalized stabilizer-code projectors.
// A general convex mixture of stabilizer states can have a positive value.
MixedBellMagic mixed_bell_magic(const Density &, std::size_t max_paulis = std::size_t{1} << 24);
MixedBellMagic mixed_bell_magic(const PauliDensity &, std::size_t max_paulis = std::size_t{1} << 24);
// Haug--Tarabunga witnesses for finite orders alpha >= 1/2. All orders share one Pauli sweep.
std::vector<MixedWitness> mixed_witnesses(const Density &, const std::vector<double> &orders);
std::vector<MixedWitness> mixed_witnesses(const PauliDensity &, const std::vector<double> &orders);
// Stabilizer-decomposition norm for one to three qubits (one for a free state).
// One qubit has a closed form. The two- and three-qubit floating-point LPs
// include every stabilizer vertex and check the primal residual and duality gap.
double robustness(const Density &);
double mana_qutrit(const Amplitudes &row_major_density); // odd-dimension Gross Wigner, bits
// Normalized qutrit amplitudes. Streams the Wigner function with O(3^m)
// scratch for m qutrits, without constructing the rank-one density matrix.
double mana_qutrit_state(const Amplitudes &normalized_amplitudes);

struct ChargeAsymmetry {
    double log_purity, log_dephased_purity, asymmetry_nats; // natural logarithms
};
// Renyi-2 asymmetry for the number of occupied qubits in a supplied subsystem.
ChargeAsymmetry charge_asymmetry(const Density &subsystem);

struct BlockMoment {
    double fourth_moment;
    double standard_error;
};
BlockMoment sample_fourth_blocks(const State &, std::size_t draws, std::uint64_t seed);
} // namespace magicq
