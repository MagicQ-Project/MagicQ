#pragma once

#include "magic.hpp"
#include <string>
#include <utility>

namespace magicq {
struct SiteTensor {
    std::size_t left = 1, physical = 2, right = 1;
    Amplitudes data; // index (left_index * physical + physical_index) * right + right_index
};
struct Truncation {
    std::size_t max_bond = 0; // zero = uncapped
    double cutoff = 1e-14;    // maximum relative discarded squared singular weight, before cap
};
struct EvolutionInfo {
    double discarded_weight_sum = 0.0; // sum over local truncations, not a global error bound
    std::size_t largest_bond = 1;
};
struct Estimate {
    double value;
    double standard_error;
    std::size_t samples;
};
struct Sre2Estimate : Estimate {
    double lower_95, upper_95; // Distribution-free Hoeffding interval, in bits.
};
struct SampledWitness {
    double log2_purity;                  // exact MPO contraction
    double log2_mean_pauli_sq;           // sampled mean of squared Pauli expectations, before clipping
    double witness_bits;                 // point estimate, constrained to the known physical bounds
    double standard_error_bits;          // delta-method error of the logarithm
    double lower_95_bits, upper_95_bits; // finite-sample Hoeffding interval
    std::size_t samples;
};
struct PauliSample {
    std::string word;               // site 0 comes first
    double log_squared_expectation; // natural logarithm
};
struct ChargeEvolution;
class MPS {
  public:
    explicit MPS(std::vector<SiteTensor> tensors);
    static MPS product(const std::string &bits); // leftmost character = site 0
    static MPS from_state(const State &, Truncation trunc = {0, 0});
    unsigned qubits() const {
        return static_cast<unsigned>(sites_.size());
    }
    const std::vector<SiteTensor> &tensors() const {
        return sites_;
    }
    State state() const;
    Density reduced(const std::vector<unsigned> &keep) const;
    // Decreasing squared Schmidt coefficients across the cut after prefix sites.
    std::vector<double> schmidt_probabilities(unsigned prefix) const;
    double entanglement_entropy(unsigned prefix) const; // von Neumann, bits
    EvolutionInfo apply(const Circuit &, Truncation trunc = {});
    std::vector<PauliSample> sample_paulis(std::size_t samples, std::uint64_t seed) const;
    Estimate sample_sre1(std::size_t samples, std::uint64_t seed) const;
    Sre2Estimate sample_sre2(std::size_t samples, std::uint64_t seed) const;
    Estimate bell_magic(std::size_t samples, std::uint64_t seed) const;

  private:
    friend ChargeEvolution tebd_u1(const std::string &, double, unsigned, double, double, Truncation);
    std::vector<SiteTensor> sites_;
    std::size_t center_ = 0; // sites to its left/right are left/right isometries
};
class MPO {
  public:
    explicit MPO(std::vector<SiteTensor> tensors); // physical index ket + 2*bra
    static MPO pure(const MPS &);
    static MPO mixture(const std::vector<double> &probabilities, const std::vector<MPS> &pure_states);
    static MPO from_verified_tensors(std::vector<SiteTensor> tensors); // caller certifies positivity
    static MPO product(const std::vector<Density> &single_site);
    static MPO from_density(const Density &, Truncation trunc = {0, 0});
    unsigned qubits() const {
        return static_cast<unsigned>(sites_.size());
    }
    const std::vector<SiteTensor> &tensors() const {
        return sites_;
    }
    Density reduced(const std::vector<unsigned> &keep) const;
    void depolarize(unsigned site, double p);
    void dephase(unsigned site, double p);
    void amplitude_damp(unsigned site, double p);
    void apply_kraus(unsigned site, const std::vector<Amplitudes> &operators);
    EvolutionInfo apply(const Circuit &, Truncation trunc = {0, 0});
    // Integer-replica contraction, capped by intermediate element count.
    Moments replica_moments(std::size_t max_elements = 2000000) const;
    // Prefixes of length 1 through count (zero = all sites), in one forward sweep.
    std::vector<Moments> prefix_moments(unsigned count = 0, std::size_t max_elements = 2000000) const;
    // All nonempty contiguous blocks with left endpoint in [start, stop), ordered
    // by left endpoint then increasing length. Zero stop/max_length means chain length.
    // max_elements limits each contraction buffer and the number of output rows.
    std::vector<Moments> interval_moments(unsigned max_length = 0, std::size_t max_elements = 2000000,
                                          unsigned start = 0, unsigned stop = 0) const;
    // Same block order. Return (probability, unnormalized octahedron margin) for
    // projection onto the two uniform computational strings. Positive certifies magic.
    std::vector<std::pair<double, double>> interval_projection(unsigned max_length = 0,
                                                               std::size_t max_elements = 2000000,
                                                               unsigned start = 0,
                                                               unsigned stop = 0) const;
    // Independent Pauli draws directly from a mixed MPO or its left prefix (0 = all sites).
    SampledWitness sample_witness2(std::size_t samples, std::uint64_t seed, unsigned prefix = 0) const;
    // All left prefixes; cap bounds the number of complex entries in one charge table.
    std::vector<ChargeAsymmetry> prefix_charge_asymmetry(unsigned count = 0,
                                                         std::size_t max_elements = 2000000) const;

  private:
    struct Verified {};
    MPO(std::vector<SiteTensor>, Verified);
    void verify_positive() const;
    std::vector<SiteTensor> sites_;
};
// Local operator row + 2*column is the physical index. Operators need no unit trace.
struct PauliTerm {
    double coefficient;
    std::string word;
};
class OperatorMPO {
  public:
    explicit OperatorMPO(std::vector<SiteTensor> sites);
    static OperatorMPO xxz(unsigned n, double delta = 1.0, double exchange = 1.0);
    // H = -exchange sum X_i X_j - field sum Z_i. Periodic chains have n links.
    static OperatorMPO ising(unsigned sites, double field, double exchange = 1.0,
                             bool periodic = false);
    // Add -parity_bias * product_i Z_i, a commuting sector-selection term.
    static OperatorMPO ising(unsigned sites, double field, double exchange, bool periodic,
                             double parity_bias);
    static OperatorMPO pauli_sum(const std::vector<PauliTerm> &terms);
    unsigned qubits() const {
        return static_cast<unsigned>(sites_.size());
    }
    const std::vector<SiteTensor> &tensors() const {
        return sites_;
    }
    Complex expectation(const MPS &state) const;

  private:
    std::vector<SiteTensor> sites_;
};
struct DmrgOptions {
    unsigned sweeps = 6;
    unsigned krylov_dimension = 24;
    double tolerance = 1e-9;
    Truncation truncation{32, 1e-12};
    unsigned local_restarts = 4;
    double initial_jitter = 1e-3;
    std::uint64_t seed = 19;
};
struct GroundState {
    MPS state;
    std::vector<double> sweep_energies;
    double max_local_residual;
    double last_discarded_weight_sum;
    bool sweep_converged;
};
GroundState dmrg(const OperatorMPO &hermitian, const MPS &initial, DmrgOptions options = {});

// ---- Real-time evolution of an MPS, exp(-i H t) with hbar = 1 ---------------------------------
// Result of a multi-step evolution. times and energies start with t = 0 and have steps + 1
// entries; energies are <H> after each step (a conservation diagnostic, not an error bound).
struct TimeEvolution {
    MPS state;
    std::vector<double> times;
    std::vector<double> energies;
    double discarded_weight_sum; // sum over local truncations, not a global error bound
    std::size_t largest_bond;
};
// Second-order TEBD of the open XXZ chain H = (exchange/4) sum (XX + YY + delta ZZ). Each
// step applies xxz_step(n, dt, delta, exchange) (even/odd/even Strang splitting) with
// MPS::apply. Trotter error is O(dt^2) per unit time; consecutive half layers are not fused.
TimeEvolution tebd_xxz(const MPS &initial, double dt, unsigned steps, double delta = 1.0,
                       double exchange = 1.0, Truncation truncation = {64, 1e-12});
struct TdvpOptions {
    unsigned krylov_dimension = 24; // Lanczos basis size per local exponential
    double tolerance = 1e-10;       // local Krylov error estimate per unit-norm exponential
    Truncation truncation{64, 1e-12};
};
// Two-site projector-splitting TDVP (Haegeman et al., doi:10.1103/PhysRevB.94.165116) with a
// symmetric left-right/right-left sweep per step: second order in dt. Two-site exponentials
// are forward by dt/2, the one-site steps between them backward by dt/2. Uses the DMRG
// environments and Lanczos basis; the operator MPO must be Hermitian and the chain must have
// at least two sites. The bond grows only up to truncation.max_bond. Starting from an MPS
// whose bonds are not full, the tangent-space projection adds an error that two-site
// growth reduces but does not remove.
TimeEvolution tdvp(const OperatorMPO &hermitian, const MPS &initial, double dt, unsigned steps,
                   TdvpOptions options = {});

// Charge-resolved second-order real-time XXZ evolution from a computational product state.
// A bond charge counts the occupied sites to its left. Only the final MPS is expanded.
struct ChargeEvolution {
    MPS state;
    double discarded_weight_sum;
    std::size_t largest_bond, largest_sector, max_sectors;
};
ChargeEvolution tebd_u1(const std::string &bits, double dt, unsigned steps, double delta = 1.,
                        double exchange = 1., Truncation truncation = {128, 1e-12});

// Fixed-occupation open XXZ sweeps. The binary seed selects the charge sector.
GroundState dmrg_u1(const std::string &bits, double delta = 1., double exchange = 1.,
                    DmrgOptions options = {});
TimeEvolution tdvp_u1(const std::string &bits, double dt, unsigned steps, double delta = 1.,
                      double exchange = 1., TdvpOptions options = {});
} // namespace magicq
