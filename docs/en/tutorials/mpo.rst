Noisy encoding with a density MPO
=================================

.. magicq-lesson:: mpo

.. code-block:: text
   :caption: Output (exact)

   largest bond 4, purity 0.82, W2 = -0.127706 bits
   log2 RoM: one noisy qubit 0.178072, sites 0 and 11 0

``MPO::product`` builds a 12-site density operator from one-site density matrices: the
20 %-depolarized :math:`T|+\rangle` on site 0 and :math:`|0\rangle` elsewhere. A CNOT
ladder spreads it over the chain. The density MPO needs bond 4, the square of the pure
bond 2, and the default ``apply`` keeps every singular value.

``replica_moments`` contracts the purity and the fourth Pauli moment of the whole chain
exactly. A Clifford circuit only permutes Pauli strings, so the purity 0.82 and
:math:`W_2 = -0.127706` of the single noisy qubit are unchanged. The two-site marginal
of sites 0 and 11 has zero log-robustness: after encoding, the magic is not visible in
that pair. ``robustness`` accepts one to three qubits.

A density MPO built from MPS or one-site density matrices and evolved without truncation
is positive by construction. When a truncated gate discards more than :math:`10^{-24}` of
the weight, positivity is checked densely; that check works up to eight sites, and a
longer chain throws and is left unchanged.
