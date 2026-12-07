Reproducing the physics studies
===============================

The programs in ``applications/`` compute the many-body results whose outputs are archived
in ``applications/data``. A standalone build compiles them by default
(``MAGICQ_APPLICATIONS``). Each program writes CSV to standard output and prints its
argument list when it is called without arguments. ``applications/README.md`` defines
every file, unit and estimator.

For every study this page gives a quick run, which finishes in seconds on a laptop, and the
full setting that produced the archived data. The quick numbers below were printed by a
Release build on an Apple M4 (Apple clang 17, libc++). The archived ensembles ran on AMD
EPYC 7H12 nodes with GCC 13.2 and libstdc++.

Four kinds of results
---------------------

Exact
   Deterministic enumeration or contraction, with no random input. The run reproduces the
   archived rows to rounding.
Sampled
   A Monte Carlo estimate from a seed, reported with its standard error. Programs that draw
   circuits or samples through ``std::normal_distribution``, ``std::discrete_distribution``
   and similar can produce different streams under libstdc++ and libc++, so the same seed
   gives statistically equivalent, not identical, results on another platform. The Pauli
   sampler of matrix product states uses raw 64-bit generator output and gives the same
   draws everywhere.
Truncated
   A matrix product state or operator with a bond cap. The archived runs repeat selected
   seeds at other caps. Agreement between caps supports a truncated value; a difference
   larger than the statistical error leaves it unresolved. A trend over a few caps is not a
   bound on the uncapped value.
Digitized
   Comparison points read from the vector paths of published figures
   (``applications/data/reference-*.csv``; sources and SHA-256 digests in
   ``reference-files.csv``). Agreement with them holds only to plotting precision, and no
   digitized value is an input to any calculation.

Setup
-----

From the repository root:

.. code-block:: sh

   cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
   cmake --build build --parallel 4

``docs/snippets/compare_csv.py`` (standard library only) compares a new CSV with archived
rows. ``COLUMN=VALUE`` arguments select the archived rows; the script prints the largest
absolute difference over the shared numeric columns:

.. code-block:: sh

   ./build/magicq_classics copies > copies.csv
   python3 docs/snippets/compare_csv.py copies.csv applications/data/copies.csv

.. code-block:: text

   3 rows, 3 shared columns, largest difference 0

The summary and plotting scripts in ``applications/plots`` need NumPy and pandas.

Exact one- and two-qubit tables
-------------------------------

``magicq_classics`` tabulates the stabilizer entropy of phase states, the robustness of a
depolarized T state, the robustness of magic-state copies, qutrit mana under white noise
and Bell magic of copies. All five tables are exact and take under a second each:

.. code-block:: sh

   for table in phase robustness copies mana; do
     ./build/magicq_classics $table > $table.csv
     python3 docs/snippets/compare_csv.py $table.csv applications/data/$table.csv
   done
   ./build/magicq_classics bell > bell.csv
   python3 docs/snippets/compare_csv.py bell.csv applications/data/bell-copies03.csv

Expected: largest difference 0 for every table except ``mana`` (about :math:`10^{-15}`).
For reference, the robustness of :math:`k = 1, 2, 3` copies of the T state is 1.41421,
1.74755 and 2.21895, and the phase state at :math:`\phi = \pi/4` has
:math:`M_2 = 0.415037` bits on one qubit and 0.830075 bits on two.

Charge asymmetry of two edge spins (Li et al.)
----------------------------------------------

Source: arXiv:2512.06775v1, Fig. 2. An open chain of 48 spins evolves under random
two-spin gates whose pairs are drawn with a power-law distance distribution (exponent
:math:`\alpha`, 48 pairs per layer); the quantity is the
Rényi-2 asymmetry :math:`\Delta S = \ln[P/(P-C)]` of the leftmost two spins, where
:math:`P` is the purity and :math:`C` the purity minus its charge-dephased value, both
averaged over the ensemble before the logarithm.

Quick run (8 sites, :math:`\alpha = 1.5`, 3 layers, cap 16, seed 731):

.. code-block:: sh

   ./build/magicq_mpemba 8 1.5 3 16 731 > li-quick.csv
   python3 -c "import csv, math
   row = next(r for r in csv.DictReader(open('li-quick.csv'))
              if (r['t'], r['preparation'], r['theta_pi']) == ('0', 'TFS', '0.2'))
   P, C = float(row['purity']), float(row['coherence'])
   print(math.log(P / (P - C)))"

The file has 36 rows: times 0 to 3, three preparations (TFS, TDWS, TNS) and
:math:`\theta/\pi \in \{0.2, 0.3, 0.4\}`. The initial value is exact and independent of the
chain: the script prints 0.357718 (0.3577181462696258 in ``mpemba-summary.csv``; the
digitized figure value is 0.357718). Later times of a single 8-site seed are a smoke test,
not a comparison: the column ``max_discarded`` already reaches 0.0148 at :math:`t = 3`
with cap 16.

Full setting: 48 sites, 20 layers, cap 48, seeds 731–780 for :math:`\alpha = 5` and 1.5,
plus caps 24 and 72 on seeds 731–734 for the convergence check (``mpemba-convergence.csv``).
Run it with ``bash applications/run_studies.sh "$PWD/build" "$PWD/results/li" 4 mpemba``
(four concurrent single-threaded processes) and collect with
``applications/plots/aggregate.py`` as described in ``applications/README.md``.

Sampled magic of the Ising ring (Liu and Clark)
-----------------------------------------------

Source: Phys. Rev. B 111, 085144 (arXiv:2405.19577v4), Fig. 5(a). The even-parity ground
state of the periodic 20-spin transverse-field Ising ring; the sampled quantity is the
fourth Pauli moment, reported as a stabilizer-entropy density in nats per site with a
delta-method standard error.

.. code-block:: sh

   ./build/magicq_ising 20 1 100000 8111

Quick run at :math:`h/J = 1` with :math:`10^5` samples (under a second): density
0.289450 ± 0.000430. The archived run uses the same seed with :math:`10^6` samples:
0.289807 ± 0.000136 (``ising.csv``); the digitized figure value is 0.289691. Full setting:
27 fields, :math:`10^6` samples each, seeds 8101–8127
(``run_studies.sh ... ising``).

Magic onset and spreading (Xiao and Ryu)
----------------------------------------

Source: arXiv:2606.13606v1, Figs. 1(e) and 2(a).

``magicq_onset`` (no arguments, exact) evaluates the annealed magic density of Haar product
spins after 0–3 sublayers on an infinite chain: 0.321928 (:math:`\log_2 5/4`), 0.383601,
0.494919 and 0.581795 bits per site. Compare with ``onset.csv`` (difference 0). The
digitized figure gives 0.383599, 0.496930 and 0.585283 for one to three sublayers.

``magicq_onset_check`` samples finite rings with the same circuits for both estimators:

.. code-block:: sh

   ./build/magicq_onset_check 6 1000 7

On 6 sites with 1000 circuits the annealed values are 0.322192 ± 0.002069, 0.384183 ±
0.001847, 0.493258 ± 0.002047 and 0.569192 ± 0.002041. The last value is low because three
sublayers wrap around a six-site ring. ``onset-finite.csv`` holds 8 sites (200,000 circuits)
and 10 sites (100,000 circuits); at 10 sites the third sublayer gives 0.581294 ± 0.000182.

``magicq_diffusion`` follows :math:`M_2` of one random charge-conserving circuit on a
periodic chain (two sublayers per period). With
:math:`2^n - 1` draws it enumerates every nonzero XOR family, so the result is exact for
that circuit (``block_se`` = 0):

.. code-block:: sh

   ./build/magicq_diffusion 8 255 4100

The plateau of this 8-site seed, the mean at periods 32, 40 and 48, is 5.874 bits. The
circuit itself is drawn from the seed through standard-library distributions, so compare
ensemble statistics across platforms, not single seeds. Full setting: 16 sites, 65535
draws, seeds 4100–4179 (``run_studies.sh ... diffusion``), with the odd-sublayer and
open-chain controls (``odd``, ``open``). ``magicq_charge_mode`` (exact) reproduces
``charge-kernel.csv`` with difference 0.

Mixed-state witnesses of many-body states (Haug and Tarabunga)
--------------------------------------------------------------

Source: arXiv:2504.18098v1 (npj Quantum Inf., doi:10.1038/s41534-026-01189-z), Figs. 2(a)
and 4. Values are in nats.

Exact replica witnesses of the left blocks of a 10-site Ising ground state (DMRG, cap 4):

.. code-block:: sh

   ./build/magicq_mixed_prefix 10 1 4 1e-13 10 replica > prefix.csv
   python3 docs/snippets/compare_csv.py prefix.csv applications/data/mixed-prefix03.csv \
     n=10 h=1 cap=4 method=replica

Expected: 10 rows, largest difference 0 on the Apple M4. Sampled witness of a 12-site block
of a 20-site chain (4096 samples, seed 15931, about a second):

.. code-block:: sh

   ./build/magicq_mixed_prefix 20 1 10 1e-14 12 sample 4096 15931

It prints :math:`W_2 = 2.558` with the 95 % interval [2.154, 3.248] and the direct
contraction 2.571. The archived 80-site run with the same block and seed gives 2.494
[2.076, 3.225] against 2.511 (``mixed-sampling03.csv``).

For Fig. 4(a), ``python3 applications/plots/summarize_referee.py critical`` recomputes the
comparison of the archived 80-site, cap-10 prefix curve with the digitized published curve:
RMS difference :math:`4.2\times10^{-5}` nats over 80 blocks, against
:math:`2.6\times10^{-3}` at cap 8. This is agreement with a figure at graph precision, not
a converged exact result.

Noisy circuits: ``magicq_noisy_witness`` evolves a mixed MPO and checks it against a dense
density matrix at every depth.

.. code-block:: sh

   ./build/magicq_noisy_witness 4 120 .002 14701 open

The column ``dense_check_error_nats`` stays below :math:`3\times10^{-15}`, and the output
matches the archived rows (``mixed-noisy-open03.csv``, ``n=4 p=0.002 seed=14701``). None of
the sixteen circuit layouts in ``referee-layouts03.csv`` reproduces the published rise of
Fig. 2(a).

Pauli sampling of matrix product states (Lami and Collura)
----------------------------------------------------------

Source: arXiv:2303.05536v2, Fig. 4. Values are in nats.

.. code-block:: sh

   ./build/magicq_mps_magic phase 10 0.25 2000 64 1e-14 9029 10
   ./build/magicq_tn_control ising 14 1 32 1e-12 9410
   ./build/magicq_mps_magic ising 14 1 2000 32 1e-12 9410

* Phase state, 10 sites, 2000 samples: :math:`M_2 = 0.28588 \pm 0.00274` against the exact
  0.287682 (:math:`\ln 4/3`) in the column ``exact_m2``.
* ``magicq_tn_control`` (about 5 s) compares the DMRG ground state of the 14-site Ising chain
  with an independent reference: fidelity 0.99999999999556, :math:`M_2` = 0.2823100849
  (reference) and 0.2823100897 (DMRG). It reproduces ``tn-ising-control03.csv`` exactly on
  the Apple M4 and to :math:`10^{-11}` against the AMD run
  (``tn-ising-control-amd03.csv``).
* The sampled :math:`M_2` of that state is 0.28655 ± 0.00263 with 2000 samples; the
  archived run with :math:`10^4` samples gives 0.28439 ± 0.00123 (``tn-ising03.csv``).

Replica contraction against exact diagonalization (Haug and Piroli)
-------------------------------------------------------------------

Source: arXiv:2207.13076v3, Fig. 4. Values are in nats.

.. code-block:: sh

   ./build/magicq_replica_ising 12 1.0 > replica.csv
   python3 docs/snippets/compare_csv.py replica.csv applications/data/replica-ising03.csv n=12 h=1

About 2 s. The absolute error against exact diagonalization falls from
:math:`3.6\times10^{-3}` at cap 2 to :math:`1.1\times10^{-5}` at cap 4 and
:math:`2.2\times10^{-7}` at cap 8. The comparison prints a largest difference of 0 against
the archived rows on the Apple M4 and :math:`3\times10^{-14}` against
``replica-ising-amd03.csv``.

All archived comparisons at once
--------------------------------

``python3 applications/plots/compare03.py`` recomputes ``comparison03.csv`` (95 comparisons)
from the archived CSVs, and ``summarize_referee.py critical`` rewrites the two
``referee-critical-*`` summaries. Both regenerate the distributed files byte for byte, so
afterwards ``git status --short applications/data`` prints nothing.

Limits
------

* Quick runs use fewer sites, samples, seeds or layers than the archived ensembles. They
  check the code path and the exact quantities, not the published curves.
* Sampled programs that use standard-library distributions give different draws under
  libstdc++ and libc++. Compare them within their standard errors.
* A truncated value is supported only as far as the archived cap checks agree; a few caps
  do not bound the uncapped result.
* Digitized references support agreement at plotting precision only.
* The Slurm scripts in ``hpc/`` use site-specific partitions and modules.
