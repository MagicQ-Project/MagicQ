Reproducing the performance measurements
========================================

The programs in ``benchmarks/`` time the exact kernels and tensor-network contractions,
and the Python drivers next to them run the timing suites whose raw samples are archived
in ``applications/data`` (``cpu03-*`` files and ``referee-timing/``). Every driver also
checks the computed values, so a timing is kept only when the result is right.

How timings are taken and reported
----------------------------------

* The drivers run each timed cell in a fresh process, with an untimed warm-up and, by
  default, seven timed repetitions, in a fixed shuffled order. The summaries use medians
  and quartiles, never the best repetition.
* A speed ratio compares two codes on the same machine and the same input (the scalar and
  MPS suites record its SHA-256 with every sample). Wall clocks from different machines
  never form a ratio.
* The suites were run three times in separately started sweeps. A *ratio range* is the
  minimum and maximum of the ratio of medians over those sweeps: an empirical range, not a
  confidence bound.
* The archived machines are an Apple M4 and AMD EPYC 7H12 nodes. Platform, compiler and
  package versions are in the ``cpu03-*.json`` files and ``benchmark-versions03.csv``.

The quick numbers below were measured on the Apple M4 (Release build, Apple clang 17) and
will differ on other machines; only the computed values are expected to agree.

Setup
-----

.. code-block:: sh

   cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
   cmake --build build --parallel 4

The C++ benchmarks and ``summarize_internal.py``, ``summarize_referee.py`` and
``summarize_hadamag.py`` need nothing else. ``summarize_scalar.py``, ``summarize_mps.py``
and ``summarize_prefix.py`` need NumPy and pandas. The external baselines need NumPy and
Qiskit (``run_scalar.py``), Qiskit Aer (``run_mps.py``, ``check_truncation.py``) or Julia
with HadaMAG.jl (``compare_hadamag.py``, ``hadamag-manifest.toml``).

Quick benchmarks
----------------

Each command takes at most a few seconds.

.. code-block:: sh

   ./build/magicq_bench 12 1 5
   ./build/magicq_bench 12 4 5

Exact :math:`M_2` of a random 12-qubit state, five repetitions with one and with four
worker threads (arguments: qubits, threads, repetitions). About 0.036 s per call with one
thread and 0.014 s with four. ``M2_bits`` is 10.0014223363 for every repetition and thread
count. The random state comes from ``std::normal_distribution`` with a fixed seed, so
another C++ standard library builds a different state and prints a different value.

.. code-block:: sh

   ./build/magicq_kernels pure 12 5 1
   ./build/magicq_kernels mixed 8 5 1

The four implementations of the Pauli fourth moment on the same input (arguments: pure or
mixed, qubits, repetitions, threads). For 12 pure qubits: ``unsigned_full`` 0.069 s,
``paired_serial`` and ``paired_parallel`` 0.035 s, ``signed_full`` 0.087 s; all four give
the same ``M2_bits``.

.. code-block:: sh

   ./build/magicq_qutrit_bench 4 3
   ./build/magicq_mixed_prefix_bench 12 4 3
   ./build/magicq_network_bench

* ``magicq_qutrit_bench`` (largest number of qutrits, repetitions) computes the same
  pure-state mana from amplitudes and through the density matrix; ``mana_bits`` agrees.
* ``magicq_mixed_prefix_bench`` (sites, pure bond cap, repetitions) contracts all prefix
  moments of a mixed 12-site MPO in about 0.031 s. Before timing it checks a four-site block
  against its dense reduced density matrix; ``block4_error`` is about
  :math:`3\times10^{-15}`.
* ``magicq_network_bench`` times replica contraction and Pauli sampling on 16 to 96 sites.
  ``W2_bits`` is the exact -0.127706 of the depolarized T state from the
  :doc:`quickstart`, spread over the chain by Clifford gates; ``sampled_M2_bits`` of the
  pure encoded state scatters around the exact 0.415037 with the printed standard error
  (about 0.042 for 128 samples).

Smoke runs of the external comparisons
--------------------------------------

The timing drivers have small settings that exercise every backend in seconds:

.. code-block:: sh

   python3 benchmarks/run_scalar.py ./build/magicq_scalar_bench results/scalar-smoke smoke
   python3 benchmarks/run_mps.py ./build/magicq_mps_bench results/mps-smoke --smoke
   python3 benchmarks/run_prefix.py ./build/magicq_mixed_prefix_bench results/prefix.csv \
     --machine local

* ``run_scalar.py ... smoke`` times two MagicQ entry points, two NumPy baselines and two
  Qiskit baselines on four qubits, pure and mixed, and prints ``84 measured rows
  verified``: every backend gave the same fourth moment to a relative :math:`10^{-10}`.
* ``run_mps.py --smoke`` evolves one circuit with MagicQ and with Qiskit Aer's
  matrix-product-state method and compares the complete block density matrices
  (``max_matrix_error`` column).
* ``run_prefix.py`` runs the full prefix suite (5 shapes, 7 repetitions; a few seconds) and
  keeps ``full_purity``, ``full_w2_bits`` and ``block4_error`` next to every timing.

Each output directory also holds ``environment.json`` with the platform and package
versions.

Full suites
-----------

Run these on an otherwise idle machine. The archived sweeps ran on the Apple M4 and on AMD
EPYC 7H12 Slurm allocations; on Linux the drivers pin each process to its cores with
``taskset``. For the ``hadamag`` sweep, ``referee_suites.py`` also needs ``--project`` with an
instantiated HadaMAG checkout.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Measurement
     - Command
   * - Scalar fourth moment against NumPy and Qiskit
     - ``python3 benchmarks/run_scalar.py ./build/magicq_scalar_bench DEST external``
       (also ``ablation`` and ``long-xor``)
   * - Pure-state :math:`M_2` against HadaMAG.jl
     - ``python3 benchmarks/compare_hadamag.py build/magicq_scalar_bench PATH/TO/HadaMAG.jl DEST``
   * - Matrix product states against Qiskit Aer
     - ``python3 benchmarks/run_mps.py ./build/magicq_mps_bench DEST``
   * - Mixed prefix contraction
     - ``python3 benchmarks/run_prefix.py ./build/magicq_mixed_prefix_bench DEST.csv --machine NAME``
   * - Second and third sweeps
     - ``python3 benchmarks/referee_suites.py {external,long-xor,hadamag} build DEST`` and
       ``python3 benchmarks/referee_internal.py build DEST --machine NAME``
   * - Sampling and replica cost against bond dimension
     - ``python3 benchmarks/referee_networks.py build DEST --machine NAME``
   * - Truncation control (no timing)
     - ``python3 benchmarks/check_truncation.py ./build/magicq_mps_bench DEST``

Every script prints its options with ``--help``. To compare a new sweep with the archive,
copy its raw tables to the ``cpu03-*`` names that the summary scripts read (see the
docstring of each ``summarize_*.py``).

Regenerating the archived summaries
-----------------------------------

The six summary scripts recompute the published timing summaries from the raw samples:

.. code-block:: sh

   for s in internal referee hadamag scalar mps prefix; do
     python3 benchmarks/summarize_$s.py
   done
   git status --short applications/data

They rewrite ``cpu03-referee-internal-ranges.csv``, ``cpu03-referee-ranges.csv`` and
``cpu03-hadamag-summary.csv`` and print the other summaries, for example::

   Apple_M4: 16 shapes, 14 with lower MagicQ median; Aer/MagicQ time ratio range 0.961 to 10.4; max entry error 7.76e-12

The rewritten files are identical to the distributed ones, so ``git status`` prints
nothing.

Limits
------

* Timings depend on the processor, memory system, compiler and background load; a quick
  run on another machine does not reproduce the archived numbers.
* The archived external baselines used the package versions recorded next to the raw
  data. Other versions of NumPy, Qiskit, Aer or HadaMAG can be faster or slower.
* Ratio ranges describe three sweeps on two machines. They are not confidence intervals
  and do not predict other hardware.
