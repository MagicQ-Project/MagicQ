Subsystem witnesses on a chain
==============================

Subsystem witness: Haug and Tarabunga,
doi:10.1038/s41534-026-01189-z. Values here are in bits; the many-body study of that
paper uses natural logarithms.

.. magicq-lesson:: block_witness

.. code-block:: text
   :caption: Output (exact)

   length 1: purity 1.000000, W2 0.415037 bits
   length 2: purity 0.500000, W2 -1.584963 bits
   length 3: purity 1.000000, W2 0.415037 bits
   two-qubit robustness 1.414214

The three-site state is :math:`T|+\rangle` on site 0 times a Bell pair on sites 1 and 2.
``MPO::prefix_moments()`` returns the moments of every left block, lengths 1 to
:math:`N`, in one sweep.

The block of length 2 is :math:`T|+\rangle` times a maximally mixed qubit. Its purity is
1/2 and :math:`W_2 = \log_2(4/3) - 2 = -1.584963`: the witness subtracts twice the
Rényi-2 entropy, and the entanglement with site 2 outweighs the magic. The robustness of
the same block is :math:`\sqrt 2`, the value of :math:`T|+\rangle` alone, because the
maximally mixed qubit is free. The program throws if either value deviates from these
closed forms.
