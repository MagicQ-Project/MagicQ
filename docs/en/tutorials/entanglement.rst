Entanglement and magic of two qubits
====================================

Mixed-canonical Schmidt decomposition: Schollwöck,
doi:10.1016/j.aop.2010.09.012. Stabilizer Rényi entropy: Leone et al.,
doi:10.1103/PhysRevLett.128.050402.

.. magicq-lesson:: entanglement

.. code-block:: text
   :caption: Output (exact)

   Bell pair: 1.000000 entanglement bits, 0.000000 magic bits
   Product T: 0.000000 entanglement bits, 0.415037 magic bits
   Mixed qubit: 1.000000 entropy bits

Entanglement and magic are independent resources. The Bell pair is maximally entangled
and a stabilizer state; :math:`T|+\rangle|0\rangle` is a product state with magic.

``MPS::entanglement_entropy(prefix)`` is the von Neumann entropy, in bits, of the first
``prefix`` sites, read from the Schmidt coefficients at that cut.
``MPO::pure(pair).replica_moments().sre2`` evaluates :math:`M_2` from the MPS by an
integer-replica contraction. The program prints :math:`\max(0, M_2)` only to hide a
roundoff of order :math:`10^{-16}` in the Bell row; the library itself never clips.
``Density::von_neumann_entropy`` gives 1 bit for the maximally mixed qubit.
