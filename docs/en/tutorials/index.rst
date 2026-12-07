Tutorials
=========

The eighteen lessons are the C++ programs in ``examples/tutorials``. Each page shows the
program itself, the command that runs it, the output it printed on an Apple M4 (Apple
clang 17, libc++), and what to check in that output. CTest runs every lesson, and
several lessons stop with an error when a checked value is wrong:

.. code-block:: sh

   ctest --test-dir build -R lesson_ --output-on-failure

Exact results (state vectors, density matrices, exact contractions) reproduce to the
printed digits on every platform. Two kinds of lines can differ:

* shot counts from ``sample_basis`` use ``std::discrete_distribution``, whose algorithm
  the C++ standard leaves to the library, so libstdc++ and libc++ draw different but
  equally valid samples from the same seed;
* timings depend on the machine.

The Pauli-sampling estimators of the tensor-network lessons use raw 64-bit generator
output and give the same draws with every standard library.

Every function used here except the callback interface ``pauli_blocks`` (lesson
:doc:`xor_trace`) is also exposed in Python under the same name; see the
:doc:`../quickstart`. The lessons build on each other in the order below.

.. The page list comes from the lessons registered in examples/CMakeLists.txt, in the
   order set by magicq_lesson_order in docs/conf.py.

.. magicq-lessons::
