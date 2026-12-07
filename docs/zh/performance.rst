复现性能测量
============

``benchmarks/`` 中的程序为精确计算内核和张量网络缩并计时；与之同目录的 Python 驱动脚本运行各计时套件，其原始样本归档在 ``applications/data`` 中（``cpu03-*`` 文件和 ``referee-timing/``）。每个驱动脚本还会核对计算结果，因此只有结果正确时计时才会被保留。

计时的测量与报告方式
--------------------

* 驱动脚本在全新的进程中运行每个计时单元：先做一次不计时的预热，然后默认进行七次计时重复，顺序为固定的打乱顺序。汇总使用中位数和四分位数，从不使用最好的那次重复。
* 速度比是在同一台机器、同一输入上对两个代码的比较（标量套件和 MPS 套件在每个样本中都记录该输入的 SHA-256）。不同机器的墙钟时间从不用来构成比值。
* 各套件共运行了三次，每次都是单独启动的一轮扫描。*比值范围*\ 指这些扫描中中位数之比的最小值和最大值：这是经验范围，不是置信界。
* 归档数据来自一台 Apple M4 和若干 AMD EPYC 7H12 节点。平台、编译器和软件包版本记录在 ``cpu03-*.json`` 文件和 ``benchmark-versions03.csv`` 中。

下文的快速测量数值是在 Apple M4 上测得的（Release 构建，Apple clang 17），在其他机器上会有所不同；只有计算出的数值应当一致。

准备工作
--------

.. code-block:: sh

   cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
   cmake --build build --parallel 4

C++ 基准程序以及 ``summarize_internal.py``、``summarize_referee.py`` 和 ``summarize_hadamag.py`` 不需要其他依赖。``summarize_scalar.py``、``summarize_mps.py`` 和 ``summarize_prefix.py`` 需要 NumPy 和 pandas。外部基线需要 NumPy 和 Qiskit（``run_scalar.py``）、Qiskit Aer（``run_mps.py``、``check_truncation.py``）或带 HadaMAG.jl 的 Julia（``compare_hadamag.py``、``hadamag-manifest.toml``）。

快速基准测试
------------

每条命令最多耗时几秒。

.. code-block:: sh

   ./build/magicq_bench 12 1 5
   ./build/magicq_bench 12 4 5

计算随机 12 量子比特态的精确 :math:`M_2`，分别用一个和四个工作线程各重复五次（参数：量子比特数、线程数、重复次数）。单线程每次调用约 0.036 s，四线程约 0.014 s。对所有重复和线程数，``M2_bits`` 均为 10.0014223363。随机态由固定种子的 ``std::normal_distribution`` 生成，因此换用另一个 C++ 标准库会构造出不同的态，并打印不同的值。

.. code-block:: sh

   ./build/magicq_kernels pure 12 5 1
   ./build/magicq_kernels mixed 8 5 1

在同一输入上运行 Pauli 四阶矩的四种实现（参数：pure 或 mixed、量子比特数、重复次数、线程数）。对 12 个纯态量子比特：``unsigned_full`` 0.069 s，``paired_serial`` 和 ``paired_parallel`` 0.035 s，``signed_full`` 0.087 s；四者给出相同的 ``M2_bits``。

.. code-block:: sh

   ./build/magicq_qutrit_bench 4 3
   ./build/magicq_mixed_prefix_bench 12 4 3
   ./build/magicq_network_bench

* ``magicq_qutrit_bench``\ （最大三能级系统（qutrit）数、重复次数）分别由振幅和经由密度矩阵计算同一个纯态的 mana；``mana_bits`` 一致。
* ``magicq_mixed_prefix_bench``\ （格点数、纯态键维上限、重复次数）约 0.031 s 完成一个 12 格点混态 MPO 全部前缀矩的缩并。计时之前，它先将一个四格点块与其稠密约化密度矩阵核对；``block4_error`` 约为 :math:`3\times10^{-15}`。
* ``magicq_network_bench`` 在 16 到 96 个格点上为复本缩并和 Pauli 采样计时。``W2_bits`` 是 :doc:`quickstart` 中退极化 T 态的精确值 -0.127706，该态经 Clifford 门分布到整条链上；纯的编码态的 ``sampled_M2_bits`` 以打印出的标准误差（128 个样本时约 0.042）在精确值 0.415037 附近散布。

外部比较的冒烟测试
------------------

计时驱动脚本提供小规模设置，可在几秒内覆盖每个后端：

.. code-block:: sh

   python3 benchmarks/run_scalar.py ./build/magicq_scalar_bench results/scalar-smoke smoke
   python3 benchmarks/run_mps.py ./build/magicq_mps_bench results/mps-smoke --smoke
   python3 benchmarks/run_prefix.py ./build/magicq_mixed_prefix_bench results/prefix.csv \
     --machine local

* ``run_scalar.py ... smoke`` 在四个量子比特上（纯态和混态）为两个 MagicQ 入口、两个 NumPy 基线和两个 Qiskit 基线计时，并打印 ``84 measured rows verified``：所有后端给出的四阶矩在相对 :math:`10^{-10}` 内一致。
* ``run_mps.py --smoke`` 分别用 MagicQ 和 Qiskit Aer 的矩阵乘积态方法演化同一条线路，并比较完整的块密度矩阵（``max_matrix_error`` 列）。
* ``run_prefix.py`` 运行完整的前缀套件（5 种形状，7 次重复；耗时几秒），并在每条计时旁保存 ``full_purity``、``full_w2_bits`` 和 ``block4_error``。

每个输出目录中还有一个 ``environment.json``，记录平台和软件包版本。

完整套件
--------

请在没有其他负载的空闲机器上运行这些套件。归档的扫描运行在 Apple M4 和 AMD EPYC 7H12 的 Slurm 分配上；在 Linux 上，驱动脚本用 ``taskset`` 将每个进程绑定到其核心。对于 ``hadamag`` 扫描，``referee_suites.py`` 还需要 ``--project`` 参数，指向一个已执行 instantiate 的 HadaMAG 检出目录。

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - 测量项目
     - 命令
   * - 标量四阶矩，对比 NumPy 和 Qiskit
     - ``python3 benchmarks/run_scalar.py ./build/magicq_scalar_bench DEST external``
       （另有 ``ablation`` 和 ``long-xor``）
   * - 纯态 :math:`M_2`，对比 HadaMAG.jl
     - ``python3 benchmarks/compare_hadamag.py build/magicq_scalar_bench PATH/TO/HadaMAG.jl DEST``
   * - 矩阵乘积态，对比 Qiskit Aer
     - ``python3 benchmarks/run_mps.py ./build/magicq_mps_bench DEST``
   * - 混态前缀缩并
     - ``python3 benchmarks/run_prefix.py ./build/magicq_mixed_prefix_bench DEST.csv --machine NAME``
   * - 第二轮和第三轮扫描
     - ``python3 benchmarks/referee_suites.py {external,long-xor,hadamag} build DEST`` 和
       ``python3 benchmarks/referee_internal.py build DEST --machine NAME``
   * - 采样与复本缩并的开销随键维数的变化
     - ``python3 benchmarks/referee_networks.py build DEST --machine NAME``
   * - 截断对照（不计时）
     - ``python3 benchmarks/check_truncation.py ./build/magicq_mps_bench DEST``

每个脚本都可用 ``--help`` 打印其选项。要将新的扫描与归档比较，请把其原始表格复制为汇总脚本所读取的 ``cpu03-*`` 文件名（见各 ``summarize_*.py`` 的 docstring）。

重新生成归档的汇总
------------------

六个汇总脚本从原始样本重新计算已发表的计时汇总：

.. code-block:: sh

   for s in internal referee hadamag scalar mps prefix; do
     python3 benchmarks/summarize_$s.py
   done
   git status --short applications/data

它们会重写 ``cpu03-referee-internal-ranges.csv``、``cpu03-referee-ranges.csv`` 和 ``cpu03-hadamag-summary.csv``，并打印其余汇总，例如： ::

   Apple_M4: 16 shapes, 14 with lower MagicQ median; Aer/MagicQ time ratio range 0.961 to 10.4; max entry error 7.76e-12

重写后的文件与随仓库分发的文件完全相同，因此 ``git status`` 不打印任何内容。

局限
----

* 计时结果取决于处理器、内存系统、编译器和后台负载；在另一台机器上的快速运行不会复现归档的数值。
* 归档的外部基线使用的是与原始数据一同记录的软件包版本。NumPy、Qiskit、Aer 或 HadaMAG 的其他版本可能更快，也可能更慢。
* 比值范围描述的是两台机器上的三轮扫描。它们不是置信区间，也不能预测其他硬件上的表现。
