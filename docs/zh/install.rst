安装
====

MagicQ 运行于 CPU。持续集成在 Linux（GCC 与 Clang）和 macOS（Apple Clang）上构建并测试 C++
库，并在 Linux x86-64、Apple 芯片的 macOS 以及 64 位 Windows 上构建并测试 Python 模块。C++
构建需要 C++17 编译器和 CMake 3.15 或更高版本；Eigen 5.0.1 已随源码附在
``third_party/eigen`` 中，因此 C++ 构建没有其他依赖，可以离线完成。

已发布的版本是 ``v0`` 标签。Python 模块和版本号 0.1.0 位于 main 分支，尚未发布；在正式发布之前，
请按下文从源码检出安装 Python 模块。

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

Python 模块
-----------

该模块需要 Python 3.9 或更高版本以及 NumPy。pip 使用 scikit-build-core 和 nanobind（作为构建依赖
自动下载）以及同一个 C++17 编译器从源码构建它。

.. code-block:: sh

   git clone https://github.com/MagicQ-Project/MagicQ.git
   cd MagicQ
   python -m pip install .
   python -c "import magicq; print(magicq.__version__)"

在源码检出中运行 Python 测试：

.. code-block:: sh

   python -m pip install ".[test]"
   python -m pytest

``magicq`` 不在 PyPI 上。其他软件源中同名的软件包不是本项目。

工作线程
--------

稠密 Pauli 内核接受工作线程数（``moments`` 与 ``fourth_moment`` 的 ``threads`` 参数）。
``threads = 0`` 时自动选择，且不会超过硬件线程数、进程的亲和性掩码或 Slurm 分配。
:doc:`tutorials/cpu` 一课演示如何为这一选择计时。
