安装
====

MagicQ 运行于 CPU。持续集成在 Linux（GCC 与 Clang）和 macOS（Apple Clang）上构建并测试 C++
库，并在 Linux x86-64 与 aarch64（glibc 与 musl）、Apple 芯片与 Intel 的 macOS 以及 64 位
Windows 上构建并测试 Python 模块。C++ 构建需要 C++17 编译器和 CMake 3.15 或更高版本；
Eigen 5.0.1 已随源码附在 ``third_party/eigen`` 中，因此 C++ 构建没有其他依赖，可以离线完成。

当前版本是 MagicQ 0.1.1（标签 ``v0.1.1``，发布于 2026-12-10）。MagicQ 0.1.0（标签 ``v0.1.0``，发布于
2026-12-08）是首个在 `PyPI <https://pypi.org/project/magicq/>`_ 上发布的版本，也是首个包含 Python
模块的版本。较早的 ``v0`` 标签只包含 C++ 库。

Python 包
---------

.. code-block:: sh

   python -m pip install magicq
   python -c "import magicq; print(magicq.__version__)"

0.1.1 的预编译 wheel 面向以下平台上的标准 CPython 3.9 至 3.15：

* glibc 2.17 或更高版本的 Linux x86-64 与 aarch64（manylinux2014）；
* musl 1.2 或更高版本的 Linux x86-64 与 aarch64，例如 Alpine（musllinux_1_2）；
* Apple 芯片与 Intel 上的 macOS 11 或更高版本；
* 64 位 Windows。

wheel 无需编译器，pip 会同时安装 NumPy。在其他平台上可以尝试从源码构建（见
`从源码构建 Python 模块`_），但这些平台不在测试范围内。自由线程 CPython 未经测试。

较旧 Linux 上的 NumPy
~~~~~~~~~~~~~~~~~~~~~

NumPy 2.3 及之后的版本只为 glibc 2.27 或更高版本提供 Linux x86-64 与 aarch64 wheel；musl 系统上
所有上述 CPython 版本都有 NumPy wheel。在更旧的 glibc 系统上（例如 glibc 2.17 的 CentOS 或
RHEL 7），MagicQ 的 wheel 仍可安装，但视 Python 版本而定，pip 可能会从源码编译 NumPy：

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - CPython
     - glibc 2.17 至 2.26 上的 NumPy
   * - 3.9、3.10
     - ``python -m pip install magicq`` 会安装 NumPy 的 wheel（2.0.2 或 2.2.6）。
   * - 3.11 至 3.13
     - 使用 ``python -m pip install --prefer-binary magicq``，pip 会安装 NumPy 2.2.6 的 wheel
       （最后一个支持 glibc 2.17 的版本），而不是从源码编译更新的 NumPy。
   * - 3.14、3.15
     - NumPy 没有适用于这些系统的 wheel，pip 会从源码编译 NumPy，这需要足够新的 C 和 C++
       编译器。使用 CPython 3.13 或更早版本可以避免这一点。

C++ 库、测试与程序
------------------

.. code-block:: sh

   git clone https://github.com/MagicQ-Project/MagicQ.git
   cd MagicQ
   cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
   cmake --build build --parallel 4
   ctest --test-dir build --output-on-failure
   ./build/magicq_lesson_first

顶层构建会编译库、C++ 测试、``examples`` 中的教程、应用程序和基准测试，所有可执行文件都位于
``build/``。下列选项可以关闭其中的部分：

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - 选项
     - 作用
   * - ``-DMAGICQ_EXAMPLES=OFF``
     - 跳过 ``examples`` 与 ``examples/tutorials``
   * - ``-DMAGICQ_APPLICATIONS=OFF``
     - 跳过 ``applications`` 中的多体程序
   * - ``-DMAGICQ_BENCHMARKS=OFF``
     - 跳过 ``benchmarks`` 中的计时程序
   * - ``-DMAGICQ_TESTS=OFF`` 或 ``-DBUILD_TESTING=OFF``
     - 跳过 C++ 测试
   * - ``-DMAGICQ_SHARED=OFF``
     - 构建静态库而不是共享库

``CMakePresets.json`` 为 CMake 3.25 或更高版本提供 ``release``、``debug``、``core``（仅库与测试）
和 ``asan-ubsan`` 预设，例如 ``cmake --preset core && cmake --build --preset core``。

在其他 CMake 项目中使用
-----------------------

安装库并链接导出的目标 ``MagicQ::magicq``：

.. code-block:: sh

   cmake --install build --prefix "$PWD/install"
   cmake -S tests/consumer -B build-consumer -DCMAKE_PREFIX_PATH="$PWD/install"
   cmake --build build-consumer
   ./build-consumer/first_magic

.. literalinclude:: ../../tests/consumer/CMakeLists.txt
   :language: cmake
   :caption: tests/consumer/CMakeLists.txt

``find_package(MagicQ 0.1 CONFIG REQUIRED)`` 还会要求兼容的版本；该软件包接受任何 0.1.x。若通过
``add_subdirectory`` 或 ``FetchContent`` 引入，MagicQ 只构建库本身，除非设置了上面的选项。

从源码构建 Python 模块
----------------------

在有合适 wheel 的平台上，从源码构建是可选的。该模块需要 Python 3.9 或更高版本以及 NumPy。pip 使用
scikit-build-core 和 nanobind（作为构建依赖自动下载）以及同一个 C++17 编译器从源码构建它。构建还需要
Python 开发头文件。多数 Linux 发行版把它们放在单独的软件包里，例如 Debian 和 Ubuntu 上的
``python3-dev``、Fedora 和 RHEL 上的 ``python3-devel``；未安装时 CMake 会报错
``Could NOT find Python (missing: Development.Module)`` 并停止。

.. code-block:: sh

   git clone https://github.com/MagicQ-Project/MagicQ.git
   cd MagicQ
   python -m pip install .
   python -c "import magicq; print(magicq.__version__)"

若要用 PyPI 上的源码分发包构建，而不是安装 wheel，请运行
``python -m pip install --no-binary magicq magicq``。

在源码检出中运行 Python 测试：

.. code-block:: sh

   python -m pip install ".[test]"
   python -m pytest

工作线程
--------

稠密 Pauli 内核接受工作线程数（``moments`` 与 ``fourth_moment`` 的 ``threads`` 参数）。
``threads = 0`` 时自动选择，且不会超过硬件线程数、进程的亲和性掩码或 Slurm 分配。
:doc:`tutorials/cpu` 一课演示如何为这一选择计时。
