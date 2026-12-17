Quickstart
==========

Start with the Python package on any supported CPU. For C++, follow
:doc:`install` to build the examples. Select a language below to run the
same calculation in either interface.

.. code-block:: bash

   python -m pip install magicq==0.7.0

For subsystem queries and interval projections, :ref:`build 0.8.0 from source <en-source>`.

For a browser session, open the :doc:`notebook gallery <gallery>`.
For the short Python solver interface, see :doc:`frontend`.

A noisy T state
---------------

The state :math:`T|+\rangle` is the standard one-qubit magic state. The program measures its
second stabilizer Rényi entropy :math:`M_2`, then mixes in 20 % depolarizing noise and
evaluates two mixed-state quantities: the exact robustness of magic and the second-order
witness :math:`W_2`.

.. tab-set::
   :sync-group: lang

   .. tab-item:: C++
      :sync: cpp

      .. literalinclude:: /../examples/tutorials/first.cpp
         :language: cpp
         :caption: examples/tutorials/first.cpp

      .. code-block:: sh

         ./build/magicq_lesson_first

   .. tab-item:: Python
      :sync: python

      .. magicq-python-run:: /snippets/first.py
         :caption: docs/snippets/first.py

All four numbers are exact; both languages print the same digits.

* :math:`\langle X\rangle = \cos(\pi/4) = 0.707107`. Qubit 0 is the least significant bit,
  and ``pauli_expectation(psi, 1, 0)`` takes the X and Z bit masks of the Pauli string.
* :math:`M_2 = \log_2(4/3) = 0.415037` bits for :math:`T|+\rangle`; it is zero for every
  stabilizer state.
* The robustness of magic of the noisy state exceeds one (its base-two logarithm is
  0.178072 > 0), so the state is still magic.
* :math:`W_2 < 0`. The witness certifies magic only when it is positive, so here it decides
  nothing. For this channel it turns positive below :math:`p \approx 0.157`, while the
  robustness stays above one up to :math:`p = 1 - 1/\sqrt{2} \approx 0.293`. The
  :doc:`tutorials/mixedmagic` lesson scans the noise strength.

.. _en-regions:

Magic in a pair
---------------

This example needs :ref:`MagicQ 0.8.0 <en-source>`. Encode the phase of a T
state across two qubits with a CNOT. Depolarize each qubit independently after the
gate. Choose the probability ``p`` that matches the purity of the interleaved
circuit at :math:`a=0.84` in :ref:`en-placement`. The support table computes
the moments for this terminal noise. The density matrix lets us check the
result and evaluate the even-parity projection.

.. magicq-python-run:: /snippets/regions.py

Each row describes an interval ``[start, stop)``, excluding the right endpoint.
Both single qubits are maximally mixed. For the pair ``[0, 2)`` the second-order
witness is negative, but the positive projection margin certifies magic.
A nonpositive margin leaves the question open.

A 32-qubit matrix product state
-------------------------------

A dense state of 32 qubits has :math:`2^{32}` amplitudes. As a matrix product state (MPS)
the same circuit needs bond dimension 2. The CNOT chain is a Clifford circuit, which does
not change stabilizer entropies, so the exact :math:`M_2` is still 0.415037 bits. The
program compares a Pauli-sampling estimate (2000 samples, seed 1) with the exact replica
contraction.

.. tab-set::
   :sync-group: lang

   .. tab-item:: C++
      :sync: cpp

      .. literalinclude:: /../examples/tutorials/mps.cpp
         :language: cpp
         :start-at: const unsigned n = 32;
         :end-at: replica_moments
         :dedent: 4
         :caption: excerpt of examples/tutorials/mps.cpp

      .. code-block:: sh

         ./build/magicq_lesson_mps

   .. tab-item:: Python
      :sync: python

      .. magicq-python-run:: /snippets/mps.py
         :caption: docs/snippets/mps.py

``sample_sre2`` returns an estimate with its standard error and a 95 % Hoeffding interval.
The interval of the run above contains the exact value. A Hoeffding interval is
conservative: at most one interval in twenty is expected to miss. The Pauli sampler
consumes raw 64-bit generator output, so the same seed gives the same draws in C++ and
Python and with every C++ standard library. ``replica_moments`` contracts the replicated
MPO exactly, with a cost linear in the number of qubits and polynomial in the bond
dimension.

Inputs: copied or borrowed
--------------------------

.. tab-set::
   :sync-group: lang

   .. tab-item:: C++
      :sync: cpp

      ``State``, ``Density``, ``MPS``, ``MPO`` and ``OperatorMPO`` own their data. Their
      constructors, and ``Density::from_matrix``, take the ``std::vector`` by value:
      ``State psi(v)`` copies ``v``, and ``State psi(std::move(v))`` takes over its buffer
      without copying. ``State::amplitudes()`` returns a ``const`` reference to the stored
      vector, valid while the state exists. Functions such as ``moments(psi)`` take their
      arguments by ``const`` reference and only read them during the call.

   .. tab-item:: Python
      :sync: python

      Every constructor (``State(...)``, ``Density.from_matrix(...)``, ``MPS(...)``,
      ``MPO(...)``, ...) copies its NumPy input into storage owned by MagicQ, and
      accessors such as ``State.amplitudes()`` return new arrays. ``moments(array)`` and
      ``fourth_moment(array)`` are the exception: they borrow a complex128 vector (pure
      state) or square matrix (density matrix) and read it in place. Borrowing never
      converts, so any other dtype or a non-contiguous array raises ``TypeError``. Do not
      write to a borrowed array from another thread until the call returns.

      .. magicq-python-run:: /snippets/numpy_inputs.py
         :caption: docs/snippets/numpy_inputs.py

Chain dynamics
------------------

These examples require MagicQ 0.2.0 or later. Both methods start from the same Néel state. Compare the central pair at fixed final time while halving the step and doubling the step count. Increase the bond cap separately. Energy conservation alone cannot establish accuracy.

.. code-block:: python

   import magicq as mq

   psi = mq.MPS.product("01" * 6)
   h = mq.OperatorMPO.xxz(12)
   for run in (mq.tdvp(h, psi, dt=0.025, steps=8),
               mq.tebd_xxz(psi, dt=0.025, steps=8)):
       rho = run.state.reduced([5, 6])
       print(run.times[-1], mq.moments(rho).witness2)

Charge sectors and square lattices
--------------------------------------------

Use a binary product state for charge-conserving XXZ. The charge counts ones to the left of a bond.
A single global cap applies across all sectors. Adjacent half steps are fused. The result expands
to an ordinary MPS, so include that memory when planning a large calculation.

Finite-grid evolution uses open boundaries and local SVD truncation. Its loss sum depends on
the tensor gauge. Double the bond cap and halve the step independently at fixed final time.
For a measured Pauli string, also vary the boundary dimension. The infinite state below is a
separate static example. Its real tensor has square rotation and mirror symmetry, with axes
(up, left, down, right, physical) and virtual dimension at most three. CTMRG monitors changes
in the corner spectrum and local X and Z. Repeat at increasing chi even after convergence.

.. code-block:: python

   import magicq as mq

   chain = mq.tebd_u1("01" * 16, dt=0.125, steps=24, truncation=mq.Truncation(128, 1e-12))
   print("Peak bond and largest charge block", chain.largest_bond, chain.largest_sector)
   print("Central witness", mq.moments(chain.state.reduced([15, 16])).witness2)

   grid = mq.PEPS.product(4, 4, "01011010" * 2)
   for cap in (2, 3):
       evolved = mq.tebd_2d(grid, dt=0.05, steps=4, max_bond=cap)
       z = evolved.state.boundary_pauli("I" * 10 + "Z" + "I" * 5, max_bond=8)
       print("PEPS bond cap", cap, "central Z", z.value.real)

   # This is a separate, infinite, static Ising wave function.
   infinite = mq.IPEPS.ising(coupling=0.43, field=0.005)
   for chi in (8, 16, 32):
       result = infinite.ctmrg(chi=chi, iterations=200, tolerance=1e-10)
       print("Environment", chi, "converged", result.converged, "Z", result.z)

Charge sectors and periodic cells
-----------------------------------

For the open XXZ chain the number of ones fixes the charge. DMRG searches that sector.
Two-site TDVP evolves the input product state. Inspect the sweep flag and energy drift,
then repeat with a larger bond cap and smaller time step.

For a finite grid, **boundary_u1** computes exact I/Z strings using a sparse frontier.
Provide one list of integer charges for each outgoing down and right leg in row-major order.
Each nonzero tensor entry must have the same site-specific value of
:math:`s+q_d+q_r-q_u-q_l`. Open incoming charges are zero. Frontier size can grow exponentially.

For a periodic cell, pass complex tensors with axes (up, left, down, right, spin).
The local full update fits an XXZ gate on a padded patch with traced outer bonds.
The finite version uses the entire open network. Both return a new state.
The fit error is local. Vary padding, boundary cap and patch radius separately.
A stable radius alone does not establish convergence in the boundary cap.
The patch example uses boundary MPS. For directional CTMRG see the following section.

.. code-block:: python

   import numpy as np

   import magicq as mq

   bits = "01" * 8
   ground = mq.dmrg_u1(bits)
   print("Energy", ground.sweep_energies[-1], "converged", ground.sweep_converged)
   run = mq.tdvp_u1(bits, 0.05, 8)
   print("Energy drift", run.energies[-1] - run.energies[0])

   grid = mq.PEPS.product(2, 2, "0110")
   labels = [[0]] * 4
   print("Parity", grid.boundary_u1("ZZZZ", labels, labels))
   finite = mq.full_update(grid, 0, 1, 0.1, max_bond=2)
   print("Finite error", finite.final_error)

   rng = np.random.default_rng(17)
   shape = (2, 2, 2, 2, 2)
   sites = [rng.normal(size=shape) + 1j * rng.normal(size=shape) for _ in range(4)]
   cell = mq.UnitCellIPEPS(2, 2, sites)
   for padding in (1, 2):
       update = mq.full_update_cell(cell, 0, 1, 0.1, padding=padding)
       print("Padding", padding, "local error", update.initial_error, update.final_error)
       for chi in (4, 8):
           m = update.state.observe(0, 0, chi=chi, iterations=6)
           print("Boundary", chi, "Z", m.z, "residual", m.residual, "converged", m.converged)

Infinite environments
---------------------

Use **UnitCellIPEPS.ctmrg_all** to measure all sites in one directional CTMRG solve.
Each site carries four corners and four edge tensors. A sweep absorbs one layer from
each direction. The projectors on the two sides of a cut come from the same
singular-value decomposition. The largest change in normalized corner spectra
is reported as **residual**. The imaginary part of a site tensor matters even though
the contraction uses real coefficients in a Hermitian basis on each doubled bond.

**full_update_infinite** optimizes a single pair in this environment. Choose distinct
sites in row-major order. The second must be the right or lower neighbour, including
periodic wraps. The gate is exp(−i dt H) for spin-1/2 XXZ with unit exchange.
The dimension of the updated bond stays fixed. At finite chi the infinite environment
is approximate. Only the chosen tensors vary during the fit. Their translated copies
change when the returned cell is repeated. Each call builds a fresh environment.

Check **environment_converged** for the input cell, then **converged** for alternating
least squares. **metric_correction** measures the relative Frobenius change from
projecting the normalized bond metric onto positive semidefinite matrices. Inspect
large corrections by increasing chi. The two fit errors are local quantities in this
metric. Recompute observables on the updated cell and check sensitivity to chi.
In the example the final fit error changes little between chi 8 and 16 while the
post-gate Z changes by about 0.00013.

.. code-block:: python

   import numpy as np

   import magicq as mq

   rng = np.random.default_rng(75)
   shape = (2, 2, 2, 2, 2)  # up, left, down, right, spin
   tensors = [rng.normal(size=shape) + 1j * rng.normal(size=shape) for _ in range(4)]
   cell = mq.UnitCellIPEPS(2, 2, tensors)
   for chi in (8, 16):
       moments = cell.ctmrg_all(chi=chi)
       if not all(m.converged for m in moments):
           raise RuntimeError("Check the CTM residuals and increase iterations or chi.")
       # The right neighbour of site 1 is site 0 in the next copy of the cell.
       gate = mq.full_update_infinite(cell, 1, 0, dt=0.1, chi=chi, sweeps=16)
       if not (gate.environment_converged and gate.converged):
           raise RuntimeError("Check the CTM and ALS tolerances separately.")
       after = gate.state.ctmrg(0, 0, chi=chi)
       if not after.converged:
           raise RuntimeError("Increase the post-gate CTM sweep budget.")
       print("chi", chi, "Z before and after", moments[0].z, after.z)
       print("Fit errors", gate.initial_error, gate.final_error, "correction", gate.metric_correction)

A qubit and a qutrit
--------------------------------

Use MagicQ 0.2.0 or later. The shared bond can retain two Schmidt values. The middle qutrit level stays empty, so the expected populations are 0.5, 0 and 0.5. For a general cell, inspect the smallest eigenvalue and repeat with a larger chi. The returned density matrix is Hermitian with unit trace. Negative eigenvalues are not clipped.

.. literalinclude:: ../../python/examples/qudit.py
   :language: python
   :start-at: import numpy

Next steps
----------

* :doc:`tutorials/index`: eighteen lessons, from states and circuits to mixed-state
  witnesses, qutrits, tensor networks and threads.
* :doc:`physics` and :doc:`performance`: commands that reproduce the physics and timing
  results, with quick seeded runs and the full settings.
* :doc:`../api/cpp/index` and :doc:`../api/python`: every public declaration.
