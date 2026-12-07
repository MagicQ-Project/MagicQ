Quickstart
==========

Two short programs, each in C++ and in Python, and the rules for which inputs MagicQ
copies and which it borrows. The C++ code is included from the tutorial lessons, which
CTest builds and runs. The Python scripts in ``docs/snippets`` run during every
documentation build, and the output shown is what they printed in that build. Build or
install MagicQ first, as described in :doc:`install`.

A noisy T state
---------------

The state :math:`T|+\rangle` is the standard one-qubit magic state. The program measures its
second stabilizer Rényi entropy :math:`M_2`, then mixes in 20 % depolarizing noise and
evaluates two mixed-state quantities: the exact robustness of magic and the second-order
witness :math:`W_2`.

.. tab-set::
   :sync-group: lang

   .. tab-item:: C++
      :sync: cpp

      .. literalinclude:: /../examples/tutorials/first.cpp
         :language: cpp
         :caption: examples/tutorials/first.cpp

      .. code-block:: sh

         ./build/magicq_lesson_first

   .. tab-item:: Python
      :sync: python

      .. magicq-python-run:: /snippets/first.py
         :caption: docs/snippets/first.py

All four numbers are exact; both languages print the same digits.

* :math:`\langle X\rangle = \cos(\pi/4) = 0.707107`. Qubit 0 is the least significant bit,
  and ``pauli_expectation(psi, 1, 0)`` takes the X and Z bit masks of the Pauli string.
* :math:`M_2 = \log_2(4/3) = 0.415037` bits for :math:`T|+\rangle`; it is zero for every
  stabilizer state.
* The robustness of magic of the noisy state exceeds one (its base-two logarithm is
  0.178072 > 0), so the state is still magic.
* :math:`W_2 < 0`. The witness certifies magic only when it is positive, so here it decides
  nothing. For this channel it turns positive below :math:`p \approx 0.157`, while the
  robustness stays above one up to :math:`p = 1 - 1/\sqrt{2} \approx 0.293`. The
  :doc:`tutorials/mixedmagic` lesson scans the noise strength.

A 32-qubit matrix product state
-------------------------------

A dense state of 32 qubits has :math:`2^{32}` amplitudes. As a matrix product state (MPS)
the same circuit needs bond dimension 2. The CNOT chain is a Clifford circuit, which does
not change stabilizer entropies, so the exact :math:`M_2` is still 0.415037 bits. The
program compares a Pauli-sampling estimate (2000 samples, seed 1) with the exact replica
contraction.

.. tab-set::
   :sync-group: lang

   .. tab-item:: C++
      :sync: cpp

      .. literalinclude:: /../examples/tutorials/mps.cpp
         :language: cpp
         :start-at: const unsigned n = 32;
         :end-at: replica_moments
         :dedent: 4
         :caption: excerpt of examples/tutorials/mps.cpp

      .. code-block:: sh

         ./build/magicq_lesson_mps

   .. tab-item:: Python
      :sync: python

      .. magicq-python-run:: /snippets/mps.py
         :caption: docs/snippets/mps.py

``sample_sre2`` returns an estimate with its standard error and a 95 % Hoeffding interval.
The interval of the run above contains the exact value. A Hoeffding interval is
conservative: at most one interval in twenty is expected to miss. The Pauli sampler
consumes raw 64-bit generator output, so the same seed gives the same draws in C++ and
Python and with every C++ standard library. ``replica_moments`` contracts the replicated
MPO exactly, with a cost linear in the number of qubits and polynomial in the bond
dimension.

Inputs: copied or borrowed
--------------------------

.. tab-set::
   :sync-group: lang

   .. tab-item:: C++
      :sync: cpp

      ``State``, ``Density``, ``MPS``, ``MPO`` and ``OperatorMPO`` own their data. Their
      constructors, and ``Density::from_matrix``, take the ``std::vector`` by value:
      ``State psi(v)`` copies ``v``, and ``State psi(std::move(v))`` takes over its buffer
      without copying. ``State::amplitudes()`` returns a ``const`` reference to the stored
      vector, valid while the state exists. Functions such as ``moments(psi)`` take their
      arguments by ``const`` reference and only read them during the call.

   .. tab-item:: Python
      :sync: python

      Every constructor (``State(...)``, ``Density.from_matrix(...)``, ``MPS(...)``,
      ``MPO(...)``, ...) copies its NumPy input into storage owned by MagicQ, and
      accessors such as ``State.amplitudes()`` return new arrays. ``moments(array)`` and
      ``fourth_moment(array)`` are the exception: they borrow a complex128 vector (pure
      state) or square matrix (density matrix) and read it in place. Borrowing never
      converts, so any other dtype or a non-contiguous array raises ``TypeError``. Do not
      write to a borrowed array from another thread until the call returns.

      .. magicq-python-run:: /snippets/numpy_inputs.py
         :caption: docs/snippets/numpy_inputs.py

Next steps
----------

* :doc:`tutorials/index`: eighteen lessons, from states and circuits to mixed-state
  witnesses, qutrits, tensor networks and threads.
* :doc:`physics` and :doc:`performance`: commands that reproduce the physics and timing
  results, with quick seeded runs and the full settings.
* :doc:`../api/cpp/index` and :doc:`../api/python`: every public declaration.
