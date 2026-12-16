#include "common.hpp"
#include <magicq/full_update.hpp>
namespace magicq::python {
using namespace nb::literals;
void bind_full_update(nb::module_ &m) {
    nb::class_<InfiniteUpdateResult>(m, "InfiniteUpdateResult",
                                     "Two-site gate fit in a CTMRG environment.")
        .def_ro("state", &InfiniteUpdateResult::state, nb::rv_policy::reference_internal,
                "Updated periodic cell.")
        .def_ro("initial_error", &InfiniteUpdateResult::initial_error, "Relative seed error.")
        .def_ro("final_error", &InfiniteUpdateResult::final_error, "Relative final fit error.")
        .def_ro("iterations", &InfiniteUpdateResult::iterations, "ALS sweeps.")
        .def_ro("converged", &InfiniteUpdateResult::converged, "Local ALS stopping criterion met.")
        .def_ro("environment_converged", &InfiniteUpdateResult::environment_converged,
                "Pre-gate CTM environment reached corner tolerance.")
        .def_ro("environment_residual", &InfiniteUpdateResult::environment_residual,
                "Last change in corner spectra.")
        .def_ro("environment_iterations", &InfiniteUpdateResult::environment_iterations,
                "CTMRG sweeps.")
        .def_ro("metric_correction", &InfiniteUpdateResult::metric_correction,
                "Relative norm of the correction to a positive Hermitian metric.");

    m.def(
        "full_update_gate",
        [](const UnitCellIPEPS &p, unsigned i, unsigned j, const MatrixIn &gate, unsigned chi,
           unsigned iterations, double ctm_tolerance, unsigned sweeps, double tolerance, size_t limit) {
            if (gate.size() > limit)
                throw std::invalid_argument("gate exceeds max_elements");
            auto values = copy_square(gate, "gate");
            return without_gil([&] {
                return full_update_gate(p, i, j, values, chi, iterations, ctm_tolerance, sweeps,
                                        tolerance, limit);
            });
        },
        "initial"_a, "first"_a, "second"_a, "gate"_a, "chi"_a = 16, "iterations"_a = 64,
        "ctm_tolerance"_a = 1e-8, "sweeps"_a = 8, "tolerance"_a = 1e-10,
        "max_elements"_a = PEPS::default_workspace,
        "Fit a square two-site matrix in the infinite CTM environment. Rows are outputs. Basis index "
        "is first * dim_second + second.");
    m.def("full_update_infinite", &full_update_infinite, "initial"_a, "first"_a, "second"_a, "dt"_a,
          "chi"_a = 16, "iterations"_a = 64, "ctm_tolerance"_a = 1e-8, "delta"_a = 1., "sweeps"_a = 8,
          "tolerance"_a = 1e-10, "max_elements"_a = PEPS::default_workspace,
          nb::call_guard<nb::gil_scoped_release>(),
          "Fit an XXZ gate on two distinct right or down neighbours in the pre-gate infinite CTMRG "
          "environment. Check both convergence flags and metric correction.");
    nb::class_<FullUpdateResult>(m, "FullUpdateResult",
                                 "State and relative Hilbert-space errors for one gate.")
        .def_ro("state", &FullUpdateResult::state, nb::rv_policy::reference_internal, "Updated PEPS.")
        .def_ro("initial_error", &FullUpdateResult::initial_error, "Error of the unweighted SVD seed.")
        .def_ro("final_error", &FullUpdateResult::final_error,
                "Relative error in the full environment.")
        .def_ro("iterations", &FullUpdateResult::iterations, "Completed alternating sweeps.")
        .def_ro("converged", &FullUpdateResult::converged, "Tolerance or improvement criterion met.");
    m.def("full_update", &full_update, "initial"_a, "first"_a, "second"_a, "dt"_a, "max_bond"_a = 2,
          "delta"_a = 1., "sweeps"_a = 8, "tolerance"_a = 1e-10,
          "max_elements"_a = PEPS::default_workspace, nb::call_guard<nb::gil_scoped_release>(),
          "Apply one XXZ gate to adjacent sites and minimize truncation error in the exact finite-grid "
          "environment.");
    nb::class_<CellUpdateResult>(m, "CellUpdateResult",
                                 "One unit-cell gate with a traced finite patch environment.")
        .def_ro("state", &CellUpdateResult::state, nb::rv_policy::reference_internal,
                "Updated cell repeated on the infinite lattice.")
        .def_ro("initial_error", &CellUpdateResult::initial_error,
                "Relative error of the SVD seed in the patch.")
        .def_ro("final_error", &CellUpdateResult::final_error,
                "Relative local fit error holding all other copies fixed.")
        .def_ro("iterations", &CellUpdateResult::iterations, "Number of alternating sweeps.")
        .def_ro("converged", &CellUpdateResult::converged,
                "Local tolerance met, independent of patch-size convergence.");
    m.def("full_update_cell", &full_update_cell, "initial"_a, "first"_a, "second"_a, "dt"_a,
          "padding"_a = 1, "delta"_a = 1., "sweeps"_a = 8, "tolerance"_a = 1e-10,
          "max_elements"_a = PEPS::default_workspace, nb::call_guard<nb::gil_scoped_release>(),
          "Apply an XXZ gate to distinct right or down cell neighbours. Increase padding to check the "
          "patch approximation.");
}
} // namespace magicq::python
