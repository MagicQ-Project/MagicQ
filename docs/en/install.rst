Installation
============

MagicQ runs on CPUs. Continuous integration builds and tests the C++ library on Linux
(GCC and Clang) and macOS (Apple Clang), and the Python module on Linux x86-64, macOS on
Apple silicon and 64-bit Windows. The C++ build needs a C++17 compiler and CMake 3.15 or
later; Eigen 5.0.1 is vendored in ``third_party/eigen``, so the C++ build has no other
dependency and works offline.

The released version is the ``v0`` tag. The Python module and the version number 0.1.0
are on the main branch and not yet released; until a release is published, install the
Python module from a checkout as shown below.

C++ library, tests and programs
-------------------------------

.. code-block:: sh

   git clone https://github.com/MagicQ-Project/MagicQ.git
   cd MagicQ
   cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
   cmake --build build --parallel 4
   ctest --test-dir build --output-on-failure
   ./build/magicq_lesson_first

A top-level build compiles the library, the C++ tests, the tutorials in ``examples``,
the applications and the benchmarks. All executables land in ``build/``. These options
switch parts off:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Option
     - Effect
   * - ``-DMAGICQ_EXAMPLES=OFF``
     - skip ``examples`` and ``examples/tutorials``
   * - ``-DMAGICQ_APPLICATIONS=OFF``
     - skip the many-body programs in ``applications``
   * - ``-DMAGICQ_BENCHMARKS=OFF``
     - skip the timing programs in ``benchmarks``
   * - ``-DMAGICQ_TESTS=OFF`` or ``-DBUILD_TESTING=OFF``
     - skip the C++ tests
   * - ``-DMAGICQ_SHARED=OFF``
     - build a static instead of a shared library

``CMakePresets.json`` provides ``release``, ``debug``, ``core`` (library and tests only)
and ``asan-ubsan`` presets for CMake 3.25 or later, for example
``cmake --preset core && cmake --build --preset core``.

Use from another CMake project
------------------------------

Install the library and link the exported target ``MagicQ::magicq``:

.. code-block:: sh

   cmake --install build --prefix "$PWD/install"
   cmake -S tests/consumer -B build-consumer -DCMAKE_PREFIX_PATH="$PWD/install"
   cmake --build build-consumer
   ./build-consumer/first_magic

.. literalinclude:: ../../tests/consumer/CMakeLists.txt
   :language: cmake
   :caption: tests/consumer/CMakeLists.txt

``find_package(MagicQ 0.1 CONFIG REQUIRED)`` additionally requests a compatible version;
the package accepts any 0.1.x. Added with ``add_subdirectory`` or ``FetchContent``, MagicQ
builds only the library unless the options above are set.

Python module
-------------

The module needs Python 3.9 or later and NumPy. pip builds it from source with
scikit-build-core and nanobind, which it downloads as build requirements, and the same
C++17 compiler.

.. code-block:: sh

   git clone https://github.com/MagicQ-Project/MagicQ.git
   cd MagicQ
   python -m pip install .
   python -c "import magicq; print(magicq.__version__)"

To run the Python tests from the checkout:

.. code-block:: sh

   python -m pip install ".[test]"
   python -m pytest

``magicq`` is not on PyPI. A package of that name on another index is not this project.

Worker threads
--------------

The dense Pauli kernels take a worker count (the ``threads`` argument of ``moments`` and
``fourth_moment``). ``threads = 0`` chooses automatically and never exceeds the hardware
threads, the process affinity mask or the Slurm allocation. :doc:`tutorials/cpu` shows
how to time the choice.
