#pragma once
#include "peps.hpp"
namespace magicq {
// Trace-normalized Hermitian one-site estimate, in row-major order.
// Negative eigenvalues are reported without projecting onto the PSD cone.
struct CtmDensity {
    Amplitudes data;
    std::size_t dimension = 0, largest_bond = 1;
    double residual = 0, hermiticity_error = 0, min_eigenvalue = 0;
    unsigned iterations = 0;
    bool converged = false;
};
struct CtmObservable {
    double x = 0, y = 0, z = 0, residual = 0, hermiticity_error = 0;
    unsigned iterations = 0;
    bool converged = false;
    std::size_t largest_bond = 1;
};
struct CellObservable {
    double x = 0, y = 0, z = 0, residual = 0;
    unsigned iterations = 0;
    bool converged = false;
    std::size_t largest_bond = 1;
    double discarded_weight_sum = 0;
};
// A rectangular cell repeated in both directions. Each tensor is ordered
// (up,left,down,right,physical). Bond dimensions may vary by edge.
// Physical dimensions may vary by site. Pauli observables require a qubit probe.
class UnitCellIPEPS {
  public:
    UnitCellIPEPS(unsigned rows, unsigned cols, std::vector<PepsTensor> tensors);
    // Boundary MPS contraction on successively larger centred patches with traced
    // outer bonds. Iteration r uses a (2r+1)-square. Vary chi independently.
    CellObservable observe(unsigned row, unsigned col, unsigned chi = 16, unsigned iterations = 32,
                           double tolerance = 1e-8) const;

    // One-site density at an arbitrary physical dimension, up to 2^20 matrix elements.
    CtmDensity ctmrg_density(unsigned row, unsigned col, unsigned chi = 16, unsigned iterations = 64,
                             double tolerance = 1e-8) const;
    // Directional CTMRG. Convergence at a fixed chi must be checked again at larger chi.
    CtmObservable ctmrg(unsigned row, unsigned col, unsigned chi = 16, unsigned iterations = 64,
                        double tolerance = 1e-8) const;
    // Share a single CTM solve across all sites in row-major order.
    std::vector<CtmObservable> ctmrg_all(unsigned chi = 16, unsigned iterations = 64,
                                         double tolerance = 1e-8) const;
    unsigned rows() const {
        return rows_;
    }
    unsigned cols() const {
        return cols_;
    }
    const std::vector<PepsTensor> &tensors() const {
        return sites_;
    }

  private:
    unsigned rows_, cols_;
    std::vector<PepsTensor> sites_;
};
} // namespace magicq
