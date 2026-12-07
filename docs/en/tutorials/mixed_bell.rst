Bell magic of mixed states
==========================

Definitions: Haug and Kim, PRX Quantum 4, 010301 (2023), doi:10.1103/PRXQuantum.4.010301,
Eqs. (8) and (9).

.. magicq-lesson:: mixed_bell

.. code-block:: text
   :caption: Output (exact)

   state  purity  B  B_m  B_am(bits)  log2_R
   T  1.000000  0.500000  0.500000  1.000000  0.500000
   noisy T  0.820000  0.647600  0.475907  0.932106  0.178072
   3:1 Z mixture  0.625000  0.717773  0.277500  0.468931  0.000000
   maximally mixed  0.500000  0.750000  0.000000  0.000000  0.000000

Bell magic is a two-copy statistic: :math:`B` is twice the probability of an
anticommuting outcome in Bell measurements on :math:`\rho\otimes\rho`, and the additive
form is :math:`-\log_2(1-B)`. ``mixed_bell_magic`` returns the uncorrected values, the
purity-corrected :math:`B_m` and :math:`B_{a,m}`, and the purity.

The robustness column is the reference. The 3:1 mixture of :math:`|0\rangle` and
:math:`|1\rangle` is a mixture of stabilizer states (:math:`\log_2 R = 0`), yet
:math:`B_m = 0.2775`. The corrected Bell magic vanishes on normalized stabilizer-code
projectors, such as the maximally mixed state, but not on every stabilizer mixture, so a
positive value does not certify magic of a mixed state.
