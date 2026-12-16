// The nanobind extension module magicq._core. The Python package magicq re-exports it.
#include "common.hpp"
#include <magicq/version.hpp>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <sstream>

namespace magicq::python {
namespace {
std::string fmt(double x) {
    std::ostringstream out;
    out.precision(12);
    out << x;
    return out.str();
}
} // namespace

void bind_results(nb::module_ &m) {
    using namespace nb::literals;
    nb::class_<Moments>(m, "Moments",
                        "Exact Pauli moments of a state. sre2 and witness2 are in bits.")
        .def_ro("purity", &Moments::purity, "tr(rho^2).")
        .def_ro("fourth_moment", &Moments::fourth_moment, "2^-N sum_P tr(rho P)^4.")
        .def_ro("sre2", &Moments::sre2,
                "Second stabilizer Renyi entropy of a pure state, or the purity-corrected "
                "diagnostic of a mixed state, in bits.")
        .def_ro("witness2", &Moments::witness2,
                "W2 = sre2 - 2 S2(rho) in bits. A positive value certifies magic.")
        .def_ro("weight_fourth", &Moments::weight_fourth,
                "Normalized fourth-moment contributions by Pauli weight 0..N.")
        .def("__repr__", [](const Moments &r) {
            return "Moments(purity=" + fmt(r.purity) + ", fourth_moment=" + fmt(r.fourth_moment) +
                   ", sre2=" + fmt(r.sre2) + ", witness2=" + fmt(r.witness2) + ")";
        });
    nb::class_<BellMagic>(m, "BellMagic")
        .def_ro("raw", &BellMagic::raw,
                "Twice the probability of anticommuting Bell differences.")
        .def_ro("additive", &BellMagic::additive, "-log2(1 - raw).")
        .def("__repr__", [](const BellMagic &r) {
            return "BellMagic(raw=" + fmt(r.raw) + ", additive=" + fmt(r.additive) + ")";
        });
    nb::class_<MixedWitness>(m, "MixedWitness",
                             "Haug-Tarabunga witness of one order, in bits. A positive witness "
                             "certifies magic; a non-positive one decides nothing.")
        .def_ro("order", &MixedWitness::order)
        .def_ro("corrected_sre", &MixedWitness::corrected_sre)
        .def_ro("witness", &MixedWitness::witness)
        .def_ro("filtered_witness", &MixedWitness::filtered_witness,
                "None for the maximally mixed state.")
        .def("__repr__", [](const MixedWitness &r) {
            return "MixedWitness(order=" + fmt(r.order) + ", witness=" + fmt(r.witness) + ")";
        });
    nb::class_<MixedBellMagic>(m, "MixedBellMagic")
        .def_ro("bell", &MixedBellMagic::bell, "Uncorrected two-copy statistic.")
        .def_ro("corrected", &MixedBellMagic::corrected, "Purity-corrected values.")
        .def_ro("purity", &MixedBellMagic::purity);
    nb::class_<ChargeAsymmetry>(m, "ChargeAsymmetry", "Renyi-2 charge asymmetry, natural logs.")
        .def_ro("log_purity", &ChargeAsymmetry::log_purity)
        .def_ro("log_dephased_purity", &ChargeAsymmetry::log_dephased_purity)
        .def_ro("asymmetry_nats", &ChargeAsymmetry::asymmetry_nats);
    nb::class_<BlockMoment>(m, "BlockMoment")
        .def_ro("fourth_moment", &BlockMoment::fourth_moment)
        .def_ro("standard_error", &BlockMoment::standard_error);
    nb::class_<ThreadTiming>(m, "ThreadTiming")
        .def_ro("threads", &ThreadTiming::threads)
        .def_ro("median_seconds", &ThreadTiming::median_seconds);
    nb::class_<ThreadTuning>(m, "ThreadTuning")
        .def_ro("fastest_threads", &ThreadTuning::fastest_threads)
        .def_ro("timings", &ThreadTuning::timings);

    nb::class_<Truncation>(m, "Truncation", "Bond truncation of tensor-network updates.")
        .def(
            "__init__",
            [](Truncation *t, std::size_t max_bond, double cutoff) {
                new (t) Truncation{max_bond, cutoff};
            },
            "max_bond"_a = Truncation{}.max_bond, "cutoff"_a = Truncation{}.cutoff)
        .def_rw("max_bond", &Truncation::max_bond, "Largest kept bond, zero = uncapped.")
        .def_rw("cutoff", &Truncation::cutoff,
                "Largest relative discarded squared singular weight, applied before the cap.")
        .def("__repr__", [](const Truncation &t) {
            return "Truncation(max_bond=" + std::to_string(t.max_bond) + ", cutoff=" +
                   fmt(t.cutoff) + ")";
        });
    nb::class_<EvolutionInfo>(m, "EvolutionInfo")
        .def_ro("discarded_weight_sum", &EvolutionInfo::discarded_weight_sum,
                "Sum over local truncations, not a global error bound.")
        .def_ro("largest_bond", &EvolutionInfo::largest_bond);
    nb::class_<Estimate>(m, "Estimate")
        .def_ro("value", &Estimate::value)
        .def_ro("standard_error", &Estimate::standard_error)
        .def_ro("samples", &Estimate::samples);
    nb::class_<Sre2Estimate, Estimate>(m, "Sre2Estimate")
        .def_ro("lower_95", &Sre2Estimate::lower_95, "Hoeffding interval, bits.")
        .def_ro("upper_95", &Sre2Estimate::upper_95);
    nb::class_<SampledWitness>(m, "SampledWitness")
        .def_ro("log2_purity", &SampledWitness::log2_purity)
        .def_ro("log2_mean_pauli_sq", &SampledWitness::log2_mean_pauli_sq)
        .def_ro("witness_bits", &SampledWitness::witness_bits)
        .def_ro("standard_error_bits", &SampledWitness::standard_error_bits)
        .def_ro("lower_95_bits", &SampledWitness::lower_95_bits)
        .def_ro("upper_95_bits", &SampledWitness::upper_95_bits)
        .def_ro("samples", &SampledWitness::samples);
    nb::class_<PauliSample>(m, "PauliSample")
        .def_ro("word", &PauliSample::word, "Site 0 comes first.")
        .def_ro("log_squared_expectation", &PauliSample::log_squared_expectation);
    nb::class_<PauliTerm>(m, "PauliTerm")
        .def(
            "__init__",
            [](PauliTerm *t, double coefficient, std::string word) {
                new (t) PauliTerm{coefficient, std::move(word)};
            },
            "coefficient"_a, "word"_a)
        .def_rw("coefficient", &PauliTerm::coefficient)
        .def_rw("word", &PauliTerm::word);
    const DmrgOptions defaults;
    nb::class_<DmrgOptions>(m, "DmrgOptions")
        .def(
            "__init__",
            [](DmrgOptions *o, unsigned sweeps, unsigned krylov_dimension, double tolerance,
               Truncation truncation, unsigned local_restarts, double initial_jitter,
               std::uint64_t seed) {
                new (o) DmrgOptions{sweeps,          krylov_dimension, tolerance, truncation,
                                    local_restarts, initial_jitter,   seed};
            },
            "sweeps"_a = defaults.sweeps, "krylov_dimension"_a = defaults.krylov_dimension,
            "tolerance"_a = defaults.tolerance, "truncation"_a = defaults.truncation,
            "local_restarts"_a = defaults.local_restarts,
            "initial_jitter"_a = defaults.initial_jitter, "seed"_a = defaults.seed)
        .def_rw("sweeps", &DmrgOptions::sweeps)
        .def_rw("krylov_dimension", &DmrgOptions::krylov_dimension)
        .def_rw("tolerance", &DmrgOptions::tolerance)
        .def_rw("truncation", &DmrgOptions::truncation)
        .def_rw("local_restarts", &DmrgOptions::local_restarts)
        .def_rw("initial_jitter", &DmrgOptions::initial_jitter)
        .def_rw("seed", &DmrgOptions::seed);
}
} // namespace magicq::python

NB_MODULE(_core, m) {
    using namespace magicq::python;
    m.doc() = "Native core of MagicQ. Import the package magicq instead.";
    m.attr("__version__") = MAGICQ_VERSION_STRING;
    nb::exception<ConcurrentAccess>(m, "ConcurrentAccessError", PyExc_RuntimeError);
    bind_results(m);
    bind_states(m);
    bind_measures(m);
    bind_networks(m);
    bind_unit_cell(m);
    bind_full_update(m);
}
