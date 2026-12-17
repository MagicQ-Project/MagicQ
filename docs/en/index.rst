English documentation
=====================

MagicQ measures the quantum resource called magic in pure and mixed states.
The Python package includes the C++17 CPU kernels. Optional backends support
CUDA and differentiable calculations. Start with a noisy qubit or run
a complete spin-chain simulation.

.. code-block:: bash

   python -m pip install magicq==0.7.0

For subsystem queries and interval projections, :ref:`build 0.8.0 from source <en-source>`.

.. grid:: 1 1 2 2
   :gutter: 2

   .. grid-item-card:: First calculation
      :link: quickstart
      :link-type: doc

      Compare a witness with exact robustness on a noisy T state.

   .. grid-item-card:: Research gallery
      :link: gallery
      :link-type: doc

      Run seven physics examples in Colab. Start with a CPU.

   .. grid-item-card:: Spin chains
      :link: frontend
      :link-type: doc

      Get the ground-state energy, entanglement entropy and a local witness.

   .. grid-item-card:: Hardware guide
      :link: benchmarks
      :link-type: doc

      Compare measured errors, run times and memory use.

The API is shared across both languages. :doc:`Python <../api/python>` · :doc:`C++ <../api/cpp/index>`

.. toctree::
   :maxdepth: 1

   install
   quickstart
   frontend
   gallery
   tutorials/index
   accelerated
   benchmarks
   physics
   performance
   publications
   docs
