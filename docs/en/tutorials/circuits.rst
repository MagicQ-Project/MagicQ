Gates and circuits
==================

.. magicq-lesson:: circuits

.. code-block:: text
   :caption: Output (the shot line is sampled)

   amplitudes: 0.707107 0 0 0.707107
   ZZ=1  XX=1  YY=-1
   shots 00, 01, 10, 11: 514 0 0 486
   hand-written CNOT differs by 0

``h(0)`` followed by ``cnot(0, 1)`` turns :math:`|00\rangle` into the Bell state
:math:`(|00\rangle+|11\rangle)/\sqrt 2`. Masks ``(0, 3)``, ``(3, 0)`` and ``(3, 3)`` are
:math:`ZZ`, :math:`XX` and :math:`YY`, with values :math:`+1, +1, -1`. Only the outcomes
00 and 11 occur.

Any unitary can enter a circuit as a ``Gate``: a list of sites and a row-major matrix.
The first listed site is the low bit of the matrix index. For ``{0, 1}`` the local index
is :math:`b_0 + 2b_1`, so the CNOT with control 0 swaps rows 1 (:math:`b_0=1, b_1=0`) and
3. The hand-written gate reproduces ``cnot`` exactly.
