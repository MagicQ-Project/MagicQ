Robustness and the W2 witness
=============================

.. magicq-lesson:: mixedmagic

.. code-block:: text
   :caption: Output (exact)

   p       log2 RoM  formula  W2
   0.0000  0.5000    0.5000   0.4150
   0.1000  0.3480    0.3480   0.1587
   0.2000  0.1781    0.1781   -0.1277
   0.3000  0.0000    0.0000   -0.4376
   0.5000  0.0000    0.0000   -1.0786

``robustness`` agrees with the closed form :math:`\log_2\max(1, \sqrt 2(1-p))` for the
depolarized :math:`T|+\rangle`. It vanishes once the Bloch vector enters the stabilizer
octahedron, at :math:`p = 1 - 1/\sqrt 2 \approx 0.293`.

:math:`W_2 = \log_2(P^3/F)` changes sign much earlier, at :math:`p \approx 0.157`
(``magicq_classics robustness`` tabulates :math:`p` in steps of 0.01). Between the two
thresholds the state is magic, yet :math:`W_2 \le 0`. A witness gives one-sided
information: a positive value proves magic, a non-positive value proves nothing.

Robustness is a linear program over all stabilizer states. MagicQ evaluates it for one
qubit (closed form) and for two or three qubits (an LP with residual and duality-gap
checks). :math:`W_2` needs only Pauli moments and scales to the system sizes of the
later lessons.
