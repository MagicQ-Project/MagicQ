#pragma once

#include "states.hpp"
#include <string>

namespace magicq {
// One PEPS site tensor of a finite open rows x cols qubit grid. Bonds that leave the grid
// have dimension 1. C order of data: (up, left, down, right, physical).
struct PepsTensor {
    std::size_t up = 1, left = 1, down = 1, right = 1, physical = 2;
    Amplitudes data;
};
struct BoundaryEstimate {
    Complex value;               // normalized Pauli expectation, including any imaginary residual
    double discarded_weight_sum; // numerator and denominator, not an error bound
    std::size_t largest_bond;    // after compression
};
// Finite, open-boundary PEPS with exact boundary contraction for small grids.
//
// Contractions sweep the grid along the cheaper orientation, one site at a time, and hold the boundary
// as an exact dense tensor over the open bonds of the current cut (no boundary-MPS truncation, so
// results are exact up to rounding). Every call first computes the largest tensor it will create; if
// that exceeds max_elements complex entries it throws std::length_error before allocating anything.
// Peak memory is about three such tensors. Cost grows exponentially with the grid width and bond
// dimension: this is a reference contraction for small grids, not an approximate large-grid method.
//
// Site (r, c) has index r * cols + c; it is character r * cols + c of every bit string or
// Pauli word, and qubit r * cols + c (least significant bit first) of state().
class PEPS {
  public:
    static constexpr std::size_t default_workspace = std::size_t{1} << 22;
    PEPS(unsigned rows, unsigned cols, std::vector<PepsTensor> row_major_tensors);
    static PEPS product(unsigned rows, unsigned cols, const std::string &bits);
    unsigned rows() const {
        return rows_;
    }
    unsigned cols() const {
        return cols_;
    }
    unsigned qubits() const {
        return rows_ * cols_;
    }
    const std::vector<PepsTensor> &tensors() const {
        return sites_;
    }
    // Largest tensor, in complex entries, of an amplitude (single layer) or of a norm or
    // expectation (double layer) contraction.
    std::size_t workspace(bool double_layer) const;
    // Unnormalized amplitude <bits|psi>.
    Complex amplitude(const std::string &bits, std::size_t max_elements = default_workspace) const;
    // <psi|psi>.
    double norm_squared(std::size_t max_elements = default_workspace) const;
    // <psi| prod_k O_k |psi> / <psi|psi> for one-qubit operators (row-major 2 x 2) on
    // distinct sites.
    Complex expectation(const std::vector<unsigned> &sites, const std::vector<Amplitudes> &operators,
                        std::size_t max_elements = default_workspace) const;
    // Normalized expectation of a Pauli word with one letter I, X, Y or Z per site.
    double pauli_expectation(const std::string &word,
                             std::size_t max_elements = default_workspace) const;
    // Exact sparse I/Z contraction. Each site has a constant physical + down + right
    // minus up minus left charge over nonzero entries. One label list per outgoing leg.
    double boundary_u1(const std::string &word, const std::vector<std::vector<int>> &down,
                       const std::vector<std::vector<int>> &right,
                       std::size_t max_entries = 100000) const;
    // Exact reduced density for a small block. keep[0] is its least significant bit.
    Density reduced(const std::vector<unsigned> &keep,
                    std::size_t max_elements = default_workspace) const;
    // Approximate contraction by successive boundary-MPS compression.
    BoundaryEstimate boundary_pauli(const std::string &word, std::size_t max_bond,
                                    double cutoff = 1e-12,
                                    std::size_t max_elements = default_workspace) const;
    // Normalized dense state, at most 16 qubits; each amplitude is one exact contraction.
    State state(std::size_t max_elements = default_workspace) const;

  private:
    unsigned rows_, cols_;
    std::vector<PepsTensor> sites_;
};

struct CornerResult {
    double x, z, residual;
    unsigned iterations;
    std::size_t kept;
    bool converged;
};
// One real qubit tensor repeated on an infinite square lattice, invariant under C4v.
// The environment dimension is chi. Residual tracks the corner spectrum and local X and Z.
class IPEPS {
  public:
    explicit IPEPS(PepsTensor tensor);
    static IPEPS ising(double coupling, double field = 0.);
    CornerResult ctmrg(unsigned chi = 32, unsigned iterations = 100, double tolerance = 1e-9) const;

  private:
    PepsTensor site_;
};
struct GridEvolution {
    PEPS state;
    double discarded_weight_sum;
    std::size_t largest_bond;
};
// Symmetric edge splitting, local SVD compression without an environment.
GridEvolution tebd_2d(const PEPS &initial, double dt, unsigned steps, std::size_t max_bond = 4,
                      double delta = 1., double cutoff = 1e-12);
} // namespace magicq
