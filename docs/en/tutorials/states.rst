State vectors and bit order
===========================

.. magicq-lesson:: states

.. code-block:: text
   :caption: Output (the last line is sampled)

   P(0)=0.5  P(1)=0.5  <X>=1
   P(0)=0.5  P(1)=0.5  <X>=-1
   index 5: <Z> on q0, q1, q2 = -1 1 -1
   1000 shots on |+>: 486 ones

``State`` takes normalized amplitudes; ``|+⟩`` and ``|−⟩`` have the same basis
probabilities and opposite :math:`\langle X\rangle`. Qubit 0 is the least significant
bit of a basis index: ``State::basis(3, 5)`` is :math:`|101\rangle` read from qubit 2 down
to qubit 0, so qubits 0 and 2 are in :math:`|1\rangle` and give
:math:`\langle Z\rangle = -1`. The Z masks 1, 2 and 4 select qubits 0, 1 and 2.

``sample_basis(shots, seed)`` returns basis indices. The count of ones is binomial with
mean 500 and standard deviation 15.8; 486 is one draw. Another C++ standard library can
print a different count for the same seed.
