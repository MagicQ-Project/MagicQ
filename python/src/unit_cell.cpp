#include "common.hpp"
#include <magicq/unit_cell.hpp>
#include <nanobind/stl/vector.h>
namespace magicq::python {
using namespace nb::literals;
void bind_unit_cell(nb::module_ &m) {
    using Input = nb::ndarray<const Complex, nb::ndim<5>, nb::c_contig, nb::device::cpu>;
    nb::class_<CtmDensity>(m, "CtmDensity", "Normalized local CTM density with positivity diagnostics.")
        .def_prop_ro(
            "data",
            [](const CtmDensity &r) {
                return numpy_array(r.data, std::vector<size_t>{r.dimension, r.dimension});
            },
            nb::rv_policy::move, "Hermitian local density matrix with no eigenvalue clipping.")
        .def_ro("dimension", &CtmDensity::dimension, "Physical dimension of the measured site.")
        .def_ro("min_eigenvalue", &CtmDensity::min_eigenvalue,
                "Smallest eigenvalue of the Hermitian density.")
        .def_ro("hermiticity_error", &CtmDensity::hermiticity_error,
                "Hermiticity error before symmetrization.")
        .def_ro("converged", &CtmDensity::converged,
                "Corner convergence and physical density at fixed chi.")
        .def_ro("largest_bond", &CtmDensity::largest_bond, "Largest retained corner dimension.")
        .def_ro("residual", &CtmDensity::residual, "Largest change in normalized corner spectra.")
        .def_ro("iterations", &CtmDensity::iterations, "Directional sweeps performed.");
    nb::class_<CtmObservable>(m, "CtmObservable",
                              "Local Pauli means and directional CTMRG diagnostics.")
        .def_ro("x", &CtmObservable::x, "X mean.")
        .def_ro("y", &CtmObservable::y, "Y mean.")
        .def_ro("z", &CtmObservable::z, "Z mean.")
        .def_ro("residual", &CtmObservable::residual, "Maximum change in normalized corner spectra.")
        .def_ro("hermiticity_error", &CtmObservable::hermiticity_error,
                "Frobenius norm of rho minus its adjoint.")
        .def_ro("converged", &CtmObservable::converged,
                "Corner stability and physical local means at fixed chi.")
        .def_ro("iterations", &CtmObservable::iterations, "Sweeps performed.")
        .def_ro("largest_bond", &CtmObservable::largest_bond, "Largest local corner dimension.");
    nb::class_<CellObservable>(m, "CellObservable",
                               "Local Pauli means and last-patch convergence diagnostics.")
        .def_ro("x", &CellObservable::x, "Local X expectation.")
        .def_ro("y", &CellObservable::y, "Local Y expectation.")
        .def_ro("z", &CellObservable::z, "Local Z expectation.")
        .def_ro("iterations", &CellObservable::iterations, "Final patch radius in lattice sites.")
        .def_ro("residual", &CellObservable::residual,
                "Largest change of a Pauli mean, including imaginary leakage.")
        .def_ro("converged", &CellObservable::converged,
                "Stability across successive radii at fixed chi.")
        .def_ro("largest_bond", &CellObservable::largest_bond,
                "Largest compressed boundary bond on the last patch.")
        .def_ro("discarded_weight_sum", &CellObservable::discarded_weight_sum,
                "Summed local losses on the final patch, not an error bound.");
    nb::class_<UnitCellIPEPS>(m, "UnitCellIPEPS",
                              "Infinite periodic square grid of complex site tensors.")
        .def(
            "__init__",
            [](UnitCellIPEPS *p, unsigned rows, unsigned cols, const std::vector<Input> &arrays) {
                std::vector<PepsTensor> sites;
                for (auto &a : arrays)
                    sites.push_back({a.shape(0), a.shape(1), a.shape(2), a.shape(3), a.shape(4),
                                     copy_elements(a.data(), a.size())});
                new (p) UnitCellIPEPS(rows, cols, std::move(sites));
            },
            "rows"_a, "cols"_a, "tensors"_a,
            "Row-major sites with axes up, left, down, right, physical. Opposite cell edges must "
            "match.")
        .def("rows", &UnitCellIPEPS::rows, "Number of rows per cell.")
        .def("cols", &UnitCellIPEPS::cols, "Number of columns per cell.")
        .def(
            "tensors",
            [](const UnitCellIPEPS &a) {
                std::vector<nb::ndarray<nb::numpy, Complex>> out;
                for (const auto &t : a.tensors()) {
                    const std::vector<size_t> shape{t.up, t.left, t.down, t.right, t.physical};
                    out.push_back(numpy_array(t.data, shape));
                }
                return out;
            },
            "Copies of the tensors in row-major order, each scaled to unit peak magnitude.")
        .def("ctmrg_density", &UnitCellIPEPS::ctmrg_density, "row"_a, "col"_a, "chi"_a = 16,
             "iterations"_a = 64, "tolerance"_a = 1e-8, nb::call_guard<nb::gil_scoped_release>(),
             "Compute a one-site density matrix for a qubit or qudit. Check convergence with chi.")
        .def("ctmrg", &UnitCellIPEPS::ctmrg, "row"_a, "col"_a, "chi"_a = 16, "iterations"_a = 64,
             "tolerance"_a = 1e-8, nb::call_guard<nb::gil_scoped_release>(),
             "Compute X, Y and Z with a directional CTMRG environment. Check convergence with chi.")
        .def("ctmrg_all", &UnitCellIPEPS::ctmrg_all, "chi"_a = 16, "iterations"_a = 64,
             "tolerance"_a = 1e-8, nb::call_guard<nb::gil_scoped_release>(),
             "Reuse one CTMRG solve for every cell site in row-major order.")
        .def("observe", &UnitCellIPEPS::observe, "row"_a, "col"_a, "chi"_a = 16, "iterations"_a = 32,
             "tolerance"_a = 1e-8, nb::call_guard<nb::gil_scoped_release>(),
             "Estimate bulk X, Y and Z on growing square patches with traced outer virtual bonds. "
             "Repeat for larger chi to check truncation.");
}
} // namespace magicq::python
