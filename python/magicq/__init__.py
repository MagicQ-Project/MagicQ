"""Nonstabilizerness (quantum magic) of pure and mixed many-body states on CPUs and optional CUDA devices.

The Python names follow the C++ library::

    import magicq

    psi = magicq.State.plus(1)
    magicq.Circuit(1).t(0).apply(psi)          # T|+>
    print(magicq.moments(psi).sre2)            # 0.415037... bits

    rho = magicq.Density.pure(psi)
    rho.depolarize(0, 0.2)
    print(magicq.moments(rho).witness2)        # -0.127706... bits (decides nothing)
    print(magicq.robustness(rho))              # 1.1314... > 1, so rho is still magic

Ownership. ``State(...)``, ``Density.from_matrix(...)``, ``MPS(...)``, ``MPO(...)`` and every
other constructor copy their NumPy input into storage owned by MagicQ, and accessors such as
``State.amplitudes()`` return NumPy copies. ``moments(array)`` and ``fourth_moment(array)`` are
the exception: they read a NumPy complex128 vector (pure state) or square matrix (density
matrix) in place, without building a State or Density. Such an array must already be
C-contiguous, aligned complex128 data on the CPU; anything else raises TypeError instead of
being converted. It is validated exactly as ``State(...)`` or ``Density.from_matrix(...)``
would validate it.

Concurrency. Heavy native work runs with the GIL released, so other Python threads keep
running. Any number of threads may read the same MagicQ object at once. A method that changes
an object (``apply``, ``depolarize``, circuit builder calls, ...) needs exclusive access; if
another thread is using the object at that moment, the call raises
``magicq.ConcurrentAccessError`` immediately and the object is left unchanged. Calls never
wait for each other, so they cannot deadlock. An array borrowed by ``moments`` or
``fourth_moment`` must not be written to until the call returns.
"""

from ._core import (
    BellMagic,
    BlockMoment,
    ChargeAsymmetry,
    Circuit,
    ConcurrentAccessError,
    Density,
    DmrgOptions,
    Estimate,
    EvolutionInfo,
    Gate,
    GroundState,
    MixedBellMagic,
    MixedWitness,
    Moments,
    MPO,
    MPS,
    OperatorMPO,
    PauliDensity,
    PauliSample,
    PauliTerm,
    SampledWitness,
    Sre2Estimate,
    State,
    ThreadTiming,
    ThreadTuning,
    Truncation,
    __version__,
    SupportMoments,
    support_moments,
    batch_moments,
    terminal_depolarization,
    bell_magic,
    charge_asymmetry,
    evolve_exact,
    fourth_moment,
    gibbs,
    mana_qutrit,
    mana_qutrit_state,
    mixed_bell_magic,
    mixed_witnesses,
    moments,
    pauli_expectation,
    reference_moments,
    renyi_entropies,
    robustness,
    sample_fourth_blocks,
    BoundaryEstimate,
    ChargeEvolution,
    CornerResult,
    IPEPS,
    GridEvolution,
    tebd_u1,
    tebd_2d,
    dmrg_u1,
    tdvp_u1,
    UnitCellIPEPS,
    InfiniteUpdateResult,
    CtmDensity,
    full_update_gate,
    CtmObservable,
    full_update_infinite,
    CellObservable,
    full_update,
    CellUpdateResult,
    full_update_cell,
    FullUpdateResult,
    PEPS,
    TdvpOptions,
    TimeEvolution,
    tdvp,
    tebd_xxz,
    tune_threads,
    xxz_hamiltonian,
    xxz_step,
)

from . import models as models
from .frontend import DMRGResult, diagnostics, dmrg
from .measurements import measure, noise_scan

from .regions import (
    IntervalMoments,
    IntervalProjection,
    interval_moments,
    interval_projection,
    subsystem_moments,
)

__all__ = [
    "SupportMoments",
    "support_moments",
    "subsystem_moments",
    "IntervalMoments",
    "IntervalProjection",
    "interval_moments",
    "interval_projection",
    "DMRGResult",
    "diagnostics",
    "measure",
    "noise_scan",
    "batch_moments",
    "terminal_depolarization",
    "BellMagic",
    "BlockMoment",
    "ChargeAsymmetry",
    "Circuit",
    "ConcurrentAccessError",
    "Density",
    "DmrgOptions",
    "Estimate",
    "EvolutionInfo",
    "Gate",
    "GroundState",
    "MixedBellMagic",
    "MixedWitness",
    "Moments",
    "MPO",
    "MPS",
    "OperatorMPO",
    "PauliDensity",
    "PauliSample",
    "PauliTerm",
    "SampledWitness",
    "Sre2Estimate",
    "State",
    "ThreadTiming",
    "ThreadTuning",
    "Truncation",
    "__version__",
    "bell_magic",
    "charge_asymmetry",
    "dmrg",
    "evolve_exact",
    "fourth_moment",
    "gibbs",
    "mana_qutrit",
    "mana_qutrit_state",
    "mixed_bell_magic",
    "mixed_witnesses",
    "moments",
    "pauli_expectation",
    "reference_moments",
    "renyi_entropies",
    "robustness",
    "sample_fourth_blocks",
    "BoundaryEstimate",
    "ChargeEvolution",
    "CornerResult",
    "IPEPS",
    "GridEvolution",
    "tebd_u1",
    "tebd_2d",
    "dmrg_u1",
    "tdvp_u1",
    "UnitCellIPEPS",
    "InfiniteUpdateResult",
    "CtmDensity",
    "full_update_gate",
    "CtmObservable",
    "full_update_infinite",
    "CellObservable",
    "full_update",
    "CellUpdateResult",
    "full_update_cell",
    "FullUpdateResult",
    "PEPS",
    "TdvpOptions",
    "TimeEvolution",
    "tdvp",
    "tebd_xxz",
    "tune_threads",
    "xxz_hamiltonian",
    "xxz_step",
]
