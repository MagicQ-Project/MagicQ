First calculation
=================

The program prepares the one-qubit magic state :math:`T|+\rangle`, measures its second
stabilizer Rényi entropy, adds 20 % depolarizing noise and evaluates two mixed-state
quantities.

.. magicq-lesson:: first

.. code-block:: text
   :caption: Output (exact)

   <X>      = 0.707107
   M2       = 0.415037 bits
   log2 RoM = 0.178072
   W2       = -0.127706 bits

A ``Circuit`` collects gates; each gate method returns the circuit, so calls chain, and
``apply`` changes the state in place. ``pauli_expectation(psi, x, z)`` takes the X and Z
bit masks of a Pauli string, so ``(1, 0)`` is :math:`\langle X\rangle`.

``moments(psi).sre2`` is the second stabilizer Rényi entropy in bits,

.. math::

   M_2 = -\log_2 \Big( 2^{-N} \sum_P \langle P\rangle^4 \Big).

For :math:`T|+\rangle` the expectations of :math:`I, X, Y, Z` are
:math:`1, 2^{-1/2}, 2^{-1/2}, 0`, so the sum is :math:`3/2` and
:math:`M_2 = \log_2(4/3) = 0.415037`.

``rho.depolarize(0, p)`` maps :math:`\rho \mapsto (1-p)\rho + p\,I/2` and shrinks the
Bloch vector :math:`r` by :math:`1-p`. For one qubit the robustness of magic is
:math:`\max(1, |r_x|+|r_y|+|r_z|) = 0.8\sqrt 2`, whose logarithm 0.178072 is positive:
the noisy state is still magic. The witness

.. math::

   W_2 = \log_2 \frac{P^3}{F}, \qquad P = \operatorname{tr}\rho^2, \qquad
   F = 2^{-N} \sum_P \operatorname{tr}(\rho P)^4,

equals :math:`M_2` on pure states. A positive :math:`W_2` certifies magic; a negative
value, as here, decides nothing. :doc:`mixedmagic` scans the noise strength.
