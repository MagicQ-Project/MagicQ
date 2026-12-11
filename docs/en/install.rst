Installation
============

MagicQ runs on CPUs. Continuous integration builds and tests the C++ library on Linux
(GCC and Clang) and macOS (Apple Clang), and the Python module on Linux x86-64 and aarch64
(glibc and musl), macOS on Apple silicon and Intel, and 64-bit Windows. The C++ build needs
a C++17 compiler and CMake 3.15 or later; Eigen 5.0.1 is vendored in ``third_party/eigen``,
so the C++ build has no other dependency and works offline.

The current release is MagicQ 0.1.1 (tag ``v0.1.1``, released 2026-12-10). MagicQ 0.1.0
(tag ``v0.1.0``, released 2026-12-08) was the first release on
`PyPI <https://pypi.org/project/magicq/>`_ and the first with the Python module. The
earlier tag ``v0`` contains only the C++ library.

Python package
--------------

.. code-block:: sh

   python -m pip install magicq
   python -c "import magicq; print(magicq.__version__)"

The prebuilt wheels for 0.1.1 target standard CPython 3.9 to 3.15 on:

* Linux x86-64 and aarch64 with glibc 2.17 or later (manylinux2014);
* Linux x86-64 and aarch64 with musl 1.2 or later, such as Alpine (musllinux_1_2);
* macOS 11 or later on Apple silicon and Intel;
* 64-bit Windows.

A wheel needs no compiler, and pip installs NumPy with it. On other platforms you can try
a source build (see `Python module from source`_); these are outside the tested matrix.
Free-threaded CPython is untested.

NumPy on older Linux
~~~~~~~~~~~~~~~~~~~~

NumPy 2.3 and later have Linux x86-64 and aarch64 wheels only for glibc 2.27 or later;
musl systems get NumPy wheels for every CPython above. On older glibc systems, such as
CentOS or RHEL 7 (glibc 2.17), the MagicQ wheel still installs, but depending on the Python
version pip may compile NumPy from source:

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - CPython
     - NumPy on glibc 2.17 to 2.26
   * - 3.9, 3.10
     - ``python -m pip install magicq`` installs a NumPy wheel (2.0.2 or 2.2.6).
   * - 3.11 to 3.13
     - ``python -m pip install --prefer-binary magicq`` installs the NumPy 2.2.6 wheel,
       the last with glibc 2.17 support, instead of compiling a newer NumPy.
   * - 3.14, 3.15
     - NumPy has no wheel for these systems, so pip compiles it from source, which needs
       C and C++ compilers recent enough for NumPy. Use CPython 3.13 or earlier to avoid
       this.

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

Python module from source
-------------------------

Where a wheel fits, building from source is optional. The module needs Python 3.9 or later
and NumPy. pip builds it from source with scikit-build-core and nanobind, which it
downloads as build requirements, and the same C++17 compiler. The build also needs the
Python development headers. Most Linux distributions package them separately, as
``python3-dev`` on Debian and Ubuntu or ``python3-devel`` on Fedora and RHEL; without
them, CMake stops with ``Could NOT find Python (missing: Development.Module)``.

.. code-block:: sh

   git clone https://github.com/MagicQ-Project/MagicQ.git
   cd MagicQ
   python -m pip install .
   python -c "import magicq; print(magicq.__version__)"

To build the source distribution from PyPI instead of installing a wheel, run
``python -m pip install --no-binary magicq magicq``.

To run the Python tests from the checkout:

.. code-block:: sh

   python -m pip install ".[test]"
   python -m pytest

Worker threads
--------------

The dense Pauli kernels take a worker count (the ``threads`` argument of ``moments`` and
``fourth_moment``). ``threads = 0`` chooses automatically and never exceeds the hardware
threads, the process affinity mask or the Slurm allocation. :doc:`tutorials/cpu` shows
how to time the choice.
