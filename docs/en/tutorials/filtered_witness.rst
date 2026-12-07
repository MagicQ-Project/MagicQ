Witness orders and the filtered witness
=======================================

Witness definitions: Haug and Tarabunga,
doi:10.1038/s41534-026-01189-z, Appendix C.

.. magicq-lesson:: filtered_witness

.. code-block:: text
   :caption: Output (exact)

   0.500000  0.183563  0.356144 bits
   1.000000  0.068896  0.356144 bits
   2.000000  -0.127706  0.356144 bits
   3.000000  -0.261550  0.356144 bits
   The maximally mixed state has no nonidentity Pauli weight.

``PauliDensity`` stores a mixed state as its :math:`4^N` real Pauli coefficients
:math:`\operatorname{tr}(\rho P)`. Circuits and depolarizing noise act on the
coefficients directly, so the state above is the same 20 %-depolarized
:math:`T|+\rangle` as in :doc:`first`.

``mixed_witnesses(rho, orders)`` evaluates every requested order :math:`\alpha \ge 1/2`
in one Pauli sweep and returns the order, the purity-corrected entropy, the witness and
the filtered witness. Order 2 reproduces :math:`W_2 = -0.127706`. Orders 1/2 and 1 are
positive for the same state, so they certify magic where :math:`W_2` does not.

The filtered witness removes the identity term. For this state the nonidentity weight
is split equally between X and Y, a flat distribution that gives the same value for
every order. After full depolarization only the identity remains and
``filtered_witness`` is empty (``std::optional`` without a value).
