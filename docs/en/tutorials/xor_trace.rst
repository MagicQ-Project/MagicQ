Inside the Pauli transform
==========================

The paired XOR block follows Huang et al., Phys. Rev. Research 8, L042005 (2026),
doi:10.1103/f7ss-6tl1.

.. magicq-lesson:: xor_trace

.. code-block:: text
   :caption: Output (exact)

   D[00] = (0.353553,-0.353553)
   D[10] = (0.000000,0.000000)
   FWHT half = (0.353553,-0.353553)  (0.353553,-0.353553)
   z = 00 01 10 11
   signed: 0.707107 0.707107 0.707107 -0.707107
   F = 0.750000
   M2 = 0.415037 bits

All Pauli strings with the same X mask :math:`x` are handled together. Their
:math:`2^N` expectations over the Z mask follow from a Walsh–Hadamard transform of the
products :math:`\psi_i \psi^*_{i\oplus x}`. Entries :math:`i` and :math:`i \oplus x` are
complex conjugates, so half of them (one representative per pair) suffice. The program
prepares :math:`(|00\rangle + e^{i\pi/4}|11\rangle)/\sqrt 2` and prints, for
:math:`x = 11`, the two representatives :math:`u, v` and their two-point transform
:math:`u \pm v`. Each signed expectation in the row is twice a real or imaginary part of
:math:`u \pm v`.

``pauli_blocks(psi, callback)`` calls the callback once per X mask with the signed row.
The row for :math:`x = 11` holds :math:`XX, YX, XY, YY` (the Z mask selects which X
becomes Y) and the program checks it against :math:`(1, 1, 1, -1)/\sqrt 2`. The fourth
moment :math:`F = 3/4` and :math:`M_2 = \log_2(4/3)` equal those of :math:`T|+\rangle`:
the CNOT is Clifford. The program returns a nonzero exit code if :math:`F` differs from
3/4.
