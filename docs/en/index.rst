English documentation
=====================

MagicQ computes nonstabilizerness ("magic") of pure and mixed states on CPUs. Every
algorithm runs in C++17; the Python module calls the same library with the same names.
A few specialized C++ routines have no Python binding; :doc:`../api/python` lists them.

* :doc:`install` builds the C++ library, its tests and programs, and the Python module.
* :doc:`quickstart` shows the same calculations in C++ and Python side by side, and which
  inputs MagicQ copies or borrows.
* :doc:`tutorials/index` walks through the eighteen C++ lessons in ``examples/tutorials``.
* :doc:`physics` reruns the many-body studies with the programs in ``applications``.
* :doc:`performance` reruns the CPU measurements with the programs in ``benchmarks``.
* :doc:`docs` builds this site and lists what the build checks.
* The :doc:`../api/index` lists every public C++ declaration and Python name.

.. toctree::
   :maxdepth: 2

   install
   quickstart
   tutorials/index
   physics
   performance
   docs
