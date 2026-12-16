#pragma once
#include "peps.hpp"
#include "unit_cell.hpp"

namespace magicq {
// Relative Hilbert-space errors before and after alternating least squares.
// Convergence means that improvement stalled or the final error met tolerance.
struct FullUpdateResult {
    PEPS state;
    double initial_error, final_error;
    unsigned iterations;
    bool converged;
};
// One real-time XXZ gate on adjacent row-major sites of an open square grid.
// All other sites contribute to the exact environment. Workspace is bounded per
// tensor, and cost can grow exponentially with width. Pass the returned state
// to the next call when applying multiple gates.
FullUpdateResult full_update(const PEPS &initial, unsigned first, unsigned second, double dt,
                             std::size_t max_bond = 2, double delta = 1., unsigned sweeps = 8,
                             double tolerance = 1e-10,
                             std::size_t max_elements = PEPS::default_workspace);
struct CellUpdateResult {
    UnitCellIPEPS state;
    double initial_error, final_error;
    unsigned iterations;
    bool converged;
};
// Optimize the selected pair on a repeated-cell patch with padding layers.
// Outer virtual legs are traced. Increase padding independently of the ALS tolerance.
CellUpdateResult full_update_cell(const UnitCellIPEPS &initial, unsigned first, unsigned second,
                                  double dt, unsigned padding = 1, double delta = 1.,
                                  unsigned sweeps = 8, double tolerance = 1e-10,
                                  size_t max_elements = PEPS::default_workspace);
struct InfiniteUpdateResult {
    UnitCellIPEPS state;
    double initial_error, final_error;
    unsigned iterations;
    bool converged;
    bool environment_converged;
    double environment_residual;
    unsigned environment_iterations;
    // Relative Frobenius distance from the trace-normalized environment
    // to its Hermitian positive semidefinite projection.
    double metric_correction;
};
// Real-time XXZ gate on distinct right/down neighbours, including wraps.
// A fresh CTMRG solve supplies the infinite environment of the input state.
// The local ALS stopping flag and CTMRG convergence flag are independent.
// Compare multiple chi values before interpreting the weighted fit errors.
InfiniteUpdateResult full_update_infinite(const UnitCellIPEPS &initial, unsigned first, unsigned second,
                                          double dt, unsigned chi = 16, unsigned iterations = 64,
                                          double ctm_tolerance = 1e-8, double delta = 1.,
                                          unsigned sweeps = 8, double tolerance = 1e-10,
                                          size_t max_elements = PEPS::default_workspace);
// Arbitrary complex two-site operator on distinct right/down neighbours.
// Row-major matrix, output states on rows and input states on columns.
// Both indices use s_first * physical_second + s_second. The dimensions
// may differ. Nonunitary operators must give a nonzero norm.
InfiniteUpdateResult full_update_gate(const UnitCellIPEPS &initial, unsigned first, unsigned second,
                                      const Amplitudes &gate, unsigned chi = 16,
                                      unsigned iterations = 64, double ctm_tolerance = 1e-8,
                                      unsigned sweeps = 8, double tolerance = 1e-10,
                                      size_t max_elements = PEPS::default_workspace);
} // namespace magicq
