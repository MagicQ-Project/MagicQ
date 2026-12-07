Sampled witness of a long mixed chain
=====================================

Witness: Haug and Tarabunga,
doi:10.1038/s41534-026-01189-z. Conditional Born sampling of a Pauli MPS: Ferris and
Vidal, doi:10.1103/PhysRevB.85.165146; Tarabunga et al.,
doi:10.1103/PhysRevLett.133.010601.

.. magicq-lesson:: sampled_witness

.. code-block:: text
   :caption: Output (sampled, seed 18409)

   four-site purity 0.852181
   sampled W2 1.272450 bits
   95% interval [1.222410, 1.324290] bits
   exact W2 1.265172 bits

The chain has 32 sites, each a :math:`T|+\rangle` state with 4 % depolarizing noise, and
CNOTs act inside the first four sites. ``sample_witness2(samples, seed, prefix)``
estimates :math:`W_2` of the left block of length ``prefix``: the purity is contracted
exactly, and the mean squared Pauli expectation is estimated from independent Pauli
strings drawn directly from the mixed MPO.

The reference is exact because :math:`W_2` is additive over the four independent noisy
qubits and the CNOTs only permute Pauli strings inside the block:
:math:`4\,W_2(p = 0.04) = 1.265172` bits. It lies inside the Hoeffding interval, and the
program throws otherwise. ``standard_error_bits`` is a delta-method error;
``lower_95_bits`` and ``upper_95_bits`` are a finite-sample bound that holds without
assumptions on the distribution.
