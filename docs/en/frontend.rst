Spin chains in Python
=====================

Start on the CPU with ``python -m pip install magicq``. The following
example requires version 0.7.0 or newer. It minimizes the total energy
of eight spins, cuts the chain in half and probes the central pair.

.. code-block:: python

   import magicq as mq

   h = mq.models.xxz(8, delta=1.0)
   run = mq.dmrg(h, chi=16, device="auto")
   print(run.device, round(run.energy, 6))
   print(round(run.entanglement(), 6), round(run.magic(), 6))

Expect ``cpu -3.374933`` followed by ``0.659277 -2.336517``.
The open XXZ chain uses exchange :math:`J=1` by default, with
:math:`S^a=\sigma^a/2`.

.. math::

   H=J\sum_j(S_j^x S_{j+1}^x+S_j^y S_{j+1}^y+\Delta S_j^z S_{j+1}^z).

For a transverse-field Ising chain, use ``mq.models.ising(8, field=1.0)``.
This model uses Pauli matrices directly, with terms
:math:`-J X_j X_{j+1}` and :math:`-h Z_j`.

Reading the output
------------------

* ``run.entanglement(4)`` is the von Neumann entropy of sites 0 through 3
  in bits. Its positive value shows entanglement across that cut.
* ``run.magic([3, 4])`` is the mixed-state witness :math:`W_2` for two
  spins in bits. A positive value above numerical uncertainty certifies
  magic. The negative result here is inconclusive. For a global
  stabilizer Rényi entropy estimate on a CPU MPS try
  ``run.state.sample_sre2(2000, 19)`` and inspect its
  ``lower_95`` and ``upper_95`` interval.
* With an odd length the cut follows the first :math:`\lfloor N/2\rfloor`
  sites. The default pair straddles the cut. Keep the returned state
  unchanged when using these methods.

Convergence
-----------

The default search starts in an alternating product state and allows six
full sweeps. The cap ``chi`` limits the number of Schmidt values kept.
On longer chains vary the cap, cutoff and initial MPS independently.

.. code-block:: python

   for cap in (4, 8, 16):
       result = mq.dmrg(h, chi=cap, sweeps=8, cutoff=1e-12)
       stats = result.raw
       print(cap, result.energy, stats.sweep_converged,
             stats.last_discarded_weight_sum, stats.max_local_residual)

Discarded weights quantify local truncations. They give no rigorous
error bound for the total energy or witness. Check that the observable
itself stabilizes. For a custom initial MPS pass ``chi`` explicitly.
The original ``mq.dmrg(h, initial, options)`` call still returns the native
``GroundState`` with full control over Krylov iterations and restarts.

Device selection
----------------

``mq.diagnostics()`` reports versions and visible accelerators. A missing
optional package has no effect on a CPU run. Auto follows the model.
A native operator uses C++ on CPU. A PyTorch MPO stays on its tensor device.
Choose ``device="cuda"`` for CuPy, ``"rocm"`` for experimental HIP CuPy or
``"numpy"`` to check the array solver on CPU. An unavailable GPU raises
an error. On ROCm, the reduced one- or two-spin density transfers to the
CPU for the witness.

For a differentiable calculation, install PyTorch and use a scalar
tensor as the anisotropy.

.. code-block:: python

   import torch

   delta = torch.tensor(0.75, dtype=torch.float64, requires_grad=True)
   run = mq.dmrg(mq.models.xxz(6, delta), chi=8, sweeps=3)
   print(torch.autograd.grad(run.magic(), delta)[0])

PyTorch uses a fixed number of sweeps. Inspect
``run.raw.discarded_weight_sum`` across **all** sweeps. Derivatives of the
finite solve require isolated local ground states and stable truncation
ranks. See :doc:`accelerated` for details.
