Stabilizer Rényi entropy
========================

Definition: Leone, Oliviero and Hamma, Phys. Rev. Lett. 128, 050402 (2022),
doi:10.1103/PhysRevLett.128.050402.

.. magicq-lesson:: magic

.. code-block:: text
   :caption: Output (exact)

   T|+>: <I> <X> <Y> <Z> = 1 0.707107 0.707107 0
   |0>: M2 = 0  (enumeration 0)
   |+>: M2 = 6.40685e-16  (enumeration 6.40685e-16)
   Bell: M2 = -6.40685e-16  (enumeration -6.40685e-16)
   T|+>: M2 = 0.415037  (enumeration 0.415037)
   T|+> T|+>: M2 = 0.830075  (enumeration 0.830075)
   Clifford on T|+> T|+>: M2 = 0.830075  (enumeration 0.830075)
   T|+>: M1 M2 M3 = 0.5 0.415037 0.339036

Stabilizer states have :math:`M_2 = 0`. The values :math:`\pm 6.4\times10^{-16}` for
:math:`|+\rangle` and the Bell pair are roundoff; MagicQ returns computed values without
clipping them. :math:`M_2` is additive for product states (two copies give twice
0.415037) and unchanged by Clifford circuits (a CNOT and a Hadamard leave 0.830075).

``moments`` uses the fast Pauli transform; ``reference_moments`` enumerates all
:math:`4^N` Pauli strings and serves as an independent check. Both agree to every printed
digit.

``renyi_entropies(psi, orders)`` evaluates

.. math::

   M_\alpha = \frac{1}{1-\alpha}\log_2 \sum_P \Xi_P^\alpha - N, \qquad
   \Xi_P = \frac{\langle P\rangle^2}{2^N},

with the Shannon limit at :math:`\alpha = 1`. For :math:`T|+\rangle`,
:math:`\Xi = (1/2, 1/4, 1/4, 0)` gives :math:`M_1 = 1/2`, :math:`M_2 = \log_2(4/3)` and
:math:`M_3 = 0.339036`; the entropies decrease with the order.
