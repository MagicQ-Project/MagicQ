CPU workers
===========

.. magicq-lesson:: cpu

.. code-block:: text
   :caption: Output on an Apple M4 (timings vary between machines)

   n=8  M2=6.02007  threads change M2 by 2.66454e-15
      median ms: 1 thread 0.409375, 4 threads 0.163541, fastest: 4
   n=10  M2=8.00544  threads change M2 by 1.95399e-14
      median ms: 1 thread 2.45904, 4 threads 1.07, fastest: 4
   n=12  M2=10.0018  threads change M2 by 1.59872e-14
      median ms: 1 thread 35.9939, 4 threads 14.2896, fastest: 4

The test states take raw 64-bit generator output, so the amplitudes and the :math:`M_2`
values are the same on every platform. The dense kernels accept a worker count as the
last argument of ``moments`` and ``fourth_moment``. Changing it reorders floating-point
sums, which moves :math:`M_2` by about :math:`10^{-14}`.

``threads = 0`` picks a count automatically: registers of up to eight qubits stay on one
worker, and the count never exceeds the hardware, the affinity mask or the Slurm
allocation. That rule is a guard, not an optimum. ``tune_threads(state, candidates)``
times the actual call (median of five rounds by default) and reports the fastest
candidate; the timing lines differ from machine to machine.
