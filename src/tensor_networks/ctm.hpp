#pragma once
#include <Eigen/Core>
#include <array>
#include <magicq/unit_cell.hpp>
namespace magicq::detail {
// A clockwise ring around the given centre. Start at NW, then U, NE, R,
// SE, D, SW, L. Edge indices are ket * dimension + bra.
struct CtmSite {
    std::array<Eigen::MatrixXcd, 4> corners;
    std::array<std::vector<Eigen::MatrixXcd>, 4> edges;
};
struct CtmEnv {
    std::vector<CtmSite> sites;
    unsigned iterations = 0;
    double residual = 0;
    bool converged = false;
};
CtmEnv solve_ctm(const UnitCellIPEPS &cell, unsigned chi, unsigned iterations, double tolerance);
} // namespace magicq::detail
