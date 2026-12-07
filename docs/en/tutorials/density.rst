Density matrices
================

.. magicq-lesson:: density

.. code-block:: text
   :caption: Output (exact)

   P(0)=0.5  rho01=0.5  purity=1  <X>=1
   P(0)=0.5  rho01=0  purity=0.5  <X>=0
   pair purity=1  half purity=0.5  half <Z>=0

``Density::pure`` and ``Density::mixture`` build :math:`|+\rangle\langle+|` and the
equal mixture of :math:`|0\rangle` and :math:`|1\rangle`. Both give :math:`P(0) = 1/2`.
Only the pure state has the off-diagonal element :math:`\rho_{01} = 1/2`, purity
:math:`\operatorname{tr}\rho^2 = 1` and :math:`\langle X\rangle = 1`. ``elements()``
returns the row-major matrix, so element 1 is :math:`\rho_{01}`.

``reduced(keep)`` traces out every qubit not listed. Half of a Bell pair is maximally
mixed: purity 1/2 and :math:`\langle Z\rangle = 0`, although the pair is pure.
