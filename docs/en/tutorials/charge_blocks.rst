Charge asymmetry of blocks
==========================

Entanglement asymmetry: Ares, Murciano and Calabrese,
doi:10.1038/s41467-023-37747-8.

.. magicq-lesson:: charge_blocks

.. code-block:: text
   :caption: Output (exact)

   1 sites   0.6931471806 nats   exact 0.6931471806
   2 sites   0.980829253 nats   exact 0.980829253
   16 sites   1.966470534 nats   exact 1.966470534
   64 sites   2.65375959 nats   exact 2.65375959
   128 sites   2.999356635 nats   exact 2.999356635
   The one-particle Bell state gives 0 nats.

The charge of a block :math:`A` is the number of its qubits in :math:`|1\rangle`. Let
:math:`\rho_{A,Q}` be the block state with coherences between different charges removed.
The Rényi-2 asymmetry, in nats, is

.. math::

   \Delta S^{(2)}_A = \ln\operatorname{tr}\rho_A^2 - \ln\operatorname{tr}\rho_{A,Q}^2 .

For a product of :math:`|+\rangle` states the block is pure and its charge is binomial,
so :math:`\operatorname{tr}\rho_{A,Q}^2 = \binom{2\ell}{\ell}/4^\ell` and
:math:`\Delta S = 2\ell\ln 2 - \ln\binom{2\ell}{\ell}`, the ``exact`` column.

``MPO::prefix_charge_asymmetry`` returns every left block of a 128-site MPO in one sweep.
``charge_asymmetry`` takes a dense subsystem. The state
:math:`(|01\rangle + |10\rangle)/\sqrt 2` has a definite charge, so its asymmetry is zero.
