C++ API reference
=================

Include ``<magicq/magicq.hpp>`` for the complete interface, or one topic header. Every
public header compiles on its own. All declarations live in namespace ``magicq`` and
link against the CMake target ``MagicQ::magicq``.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Header
     - Contents
   * - :doc:`magicq/types.hpp, magicq/version.hpp <types>`
     - ``Complex``, ``Amplitudes``, the version string and version macros
   * - :doc:`magicq/states.hpp <states>`
     - ``State``, ``Density``, ``PauliDensity``, noise channels, exact evolution, Gibbs states
   * - :doc:`magicq/circuits.hpp <circuits>`
     - ``Gate``, ``Circuit`` and the XXZ Trotter step
   * - :doc:`magicq/magic.hpp <magic>`
     - Pauli spectra, stabilizer Rényi entropies, witnesses, robustness, Bell magic, mana,
       charge asymmetry, support tables and subsystem moments
   * - :doc:`magicq/tensor_networks.hpp <tensor_networks>`
     - ``MPS``, ``MPO``, ``OperatorMPO``, DMRG, replica contractions,
       interval moments, projection tests and Pauli sampling
   * - :doc:`magicq/models.hpp <models>`
     - Many-body kernels used by the applications: edge replica, Ising ring sampler,
       Haar charge gates, onset and diffusion kernels
   * - :doc:`magicq/parallel.hpp <parallel>`
     - Worker-count timing for the dense Pauli kernels

Conventions shared by every header:

* Qubit 0 is the least significant bit of a basis index. Index 5 (binary ``101``) on
  three qubits has qubits 0 and 2 in state 1.
* Matrices crossing the public boundary are dense, row-major ``Amplitudes``. For a gate
  on sites ``{a, b}``, site ``a`` is the low bit of the local index.
* A Pauli string is given by two bit masks ``x`` and ``z``. A set bit in ``x`` only is
  X, in ``z`` only is Z, in both is Y. ``pauli_expectation(psi, 1, 0)`` is
  :math:`\langle X_0\rangle`.
* Entropies and magic measures are in bits unless the member name says nats.

.. toctree::
   :hidden:

   types
   states
   circuits
   magic
   tensor_networks
   models
   parallel
