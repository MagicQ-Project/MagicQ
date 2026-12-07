复现物理研究
============

``applications/`` 中的程序计算多体结果，其输出归档在 ``applications/data`` 中。独立构建默认会编译这些程序（``MAGICQ_APPLICATIONS``）。每个程序都把 CSV 写到标准输出，不带参数调用时会打印其参数列表。``applications/README.md`` 定义了每个文件、单位和估计量。

本页对每项研究都给出一个快速运行（在笔记本电脑上几秒内完成），以及生成归档数据的完整设置。下文的快速运行数值由 Apple M4 上的 Release 构建打印（Apple clang 17，libc++）。归档的系综在 AMD EPYC 7H12 节点上用 GCC 13.2 和 libstdc++ 运行。

四类结果
--------

精确
   确定性的枚举或缩并，不含任何随机输入。运行结果在舍入误差内复现归档的数据行。
采样
   由种子得到的 Monte Carlo 估计，并报告其标准误差。通过 ``std::normal_distribution``、``std::discrete_distribution`` 等分布抽取线路或样本的程序，在 libstdc++ 和 libc++ 下可能产生不同的随机数流，因此同一种子在另一平台上给出的结果在统计上等价，但并不相同。矩阵乘积态的 Pauli 采样器使用 64 位生成器的原始输出，在所有平台上给出相同的抽样。
截断
   带键维上限的矩阵乘积态或矩阵乘积算符。归档运行在其他键维上限下重复了部分种子。不同键维上限之间的一致支持该截断值；若差异大于统计误差，该值仍无定论。少数几个键维上限下的趋势并不构成无上限值的界。
数字化
   从已发表图像的矢量路径中读取的比较点（``applications/data/reference-*.csv``；来源和 SHA-256 摘要见 ``reference-files.csv``）。与这些点的一致仅在绘图精度内成立，且任何数字化数值都不作为任何计算的输入。

准备工作
--------

在仓库根目录下执行：

.. code-block:: sh

   cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
   cmake --build build --parallel 4

``docs/snippets/compare_csv.py``\ （只依赖标准库）将新生成的 CSV 与归档行比较。``COLUMN=VALUE`` 形式的参数用于选取归档行；脚本打印共有数值列上的最大绝对差：

.. code-block:: sh

   ./build/magicq_classics copies > copies.csv
   python3 docs/snippets/compare_csv.py copies.csv applications/data/copies.csv

.. code-block:: text

   3 rows, 3 shared columns, largest difference 0

``applications/plots`` 中的汇总和绘图脚本需要 NumPy 和 pandas。

单量子比特与双量子比特的精确表格
--------------------------------

``magicq_classics`` 给出以下表格：相位态的稳定子熵、退极化 T 态的鲁棒性、多份魔术态拷贝的鲁棒性、白噪声下三能级系统（qutrit）的 mana，以及多份拷贝的 Bell 非稳定子性（Bell magic）。五个表格均为精确结果，每个用时不到一秒：

.. code-block:: sh

   for table in phase robustness copies mana; do
     ./build/magicq_classics $table > $table.csv
     python3 docs/snippets/compare_csv.py $table.csv applications/data/$table.csv
   done
   ./build/magicq_classics bell > bell.csv
   python3 docs/snippets/compare_csv.py bell.csv applications/data/bell-copies03.csv

预期结果：除 ``mana`` 的最大差约为 :math:`10^{-15}` 外，其余每个表格的最大差均为 0。作为参考，T 态 :math:`k = 1, 2, 3` 份拷贝的鲁棒性分别为 1.41421、1.74755 和 2.21895；:math:`\phi = \pi/4` 的相位态在单个量子比特上为 :math:`M_2 = 0.415037` 比特，在两个量子比特上为 0.830075 比特。

两个边缘自旋的电荷不对称性（Li 等）
------------------------------------

来源：arXiv:2512.06775v1，Fig. 2。48 个自旋组成的开链在随机双自旋门作用下演化，门所作用的自旋对按幂律距离分布抽取（指数 :math:`\alpha`，每层 48 对）；所求量是最左侧两个自旋的 Rényi-2 不对称性 :math:`\Delta S = \ln[P/(P-C)]`，其中 :math:`P` 为纯度，:math:`C` 为纯度减去其电荷退相位后的值，二者都先在系综上平均，再取对数。

快速运行（8 个格点，:math:`\alpha = 1.5`，3 层，键维上限 16，种子 731）：

.. code-block:: sh

   ./build/magicq_mpemba 8 1.5 3 16 731 > li-quick.csv
   python3 -c "import csv, math
   row = next(r for r in csv.DictReader(open('li-quick.csv'))
              if (r['t'], r['preparation'], r['theta_pi']) == ('0', 'TFS', '0.2'))
   P, C = float(row['purity']), float(row['coherence'])
   print(math.log(P / (P - C)))"

文件共 36 行：时间 0 到 3，三种制备（TFS、TDWS、TNS），以及 :math:`\theta/\pi \in \{0.2, 0.3, 0.4\}`。初始值是精确的，且与链无关：脚本打印 0.357718（``mpemba-summary.csv`` 中为 0.3577181462696258；数字化的图中数值为 0.357718）。单个 8 格点种子在之后各时刻的结果是冒烟测试，而不是比较：在键维上限 16 下，``max_discarded`` 列在 :math:`t = 3` 时已达到 0.0148。

完整设置：48 个格点，20 层，键维上限 48，:math:`\alpha = 5` 和 1.5 均使用种子 731–780；另在种子 731–734 上以键维上限 24 和 72 运行，用于收敛检验（``mpemba-convergence.csv``）。用 ``bash applications/run_studies.sh "$PWD/build" "$PWD/results/li" 4 mpemba`` 运行（四个并发的单线程进程），并按 ``applications/README.md`` 中的说明用 ``applications/plots/aggregate.py`` 汇总。

Ising 环的采样非稳定子性（Liu 和 Clark）
----------------------------------------

来源：Phys. Rev. B 111, 085144（arXiv:2405.19577v4），Fig. 5(a)。对象是周期性 20 自旋横场 Ising 环的偶宇称基态；采样量是 Pauli 四阶矩，以稳定子熵密度的形式报告，单位为每格点奈特（nats），并附 delta 方法给出的标准误差。

.. code-block:: sh

   ./build/magicq_ising 20 1 100000 8111

在 :math:`h/J = 1`、:math:`10^5` 个样本下快速运行（不到一秒）：密度为 0.289450 ± 0.000430。归档运行使用同一种子和 :math:`10^6` 个样本：0.289807 ± 0.000136（``ising.csv``）；数字化的图中数值为 0.289691。完整设置：27 个场强，每个 :math:`10^6` 个样本，种子 8101–8127（``run_studies.sh ... ising``）。

非稳定子性的产生与扩散（Xiao 和 Ryu）
-------------------------------------

来源：arXiv:2606.13606v1，Figs. 1(e) 和 2(a)。

``magicq_onset``\ （无参数，精确）计算无限长链上 Haar 随机乘积自旋经过 0–3 个子层后的退火非稳定子性密度：每格点 0.321928（:math:`\log_2 5/4`）、0.383601、0.494919 和 0.581795 比特。可与 ``onset.csv`` 比较（差为 0）。数字化的图对一到三个子层给出 0.383599、0.496930 和 0.585283。

``magicq_onset_check`` 对有限环进行采样，两种估计量使用相同的线路：

.. code-block:: sh

   ./build/magicq_onset_check 6 1000 7

在 6 个格点、1000 条线路下，退火值为 0.322192 ± 0.002069、0.384183 ± 0.001847、0.493258 ± 0.002047 和 0.569192 ± 0.002041。最后一个值偏低，因为三个子层在六格点的环上发生了回绕。``onset-finite.csv`` 包含 8 个格点（200,000 条线路）和 10 个格点（100,000 条线路）的结果；在 10 个格点上，第三个子层给出 0.581294 ± 0.000182。

``magicq_diffusion`` 追踪周期链（每个周期两个子层）上一条随机电荷守恒线路的 :math:`M_2`。抽取 :math:`2^n - 1` 次时，它会枚举每一个非零 XOR 族，因此对该线路而言结果是精确的（``block_se`` = 0）：

.. code-block:: sh

   ./build/magicq_diffusion 8 255 4100

这个 8 格点种子的平台值（第 32、40 和 48 个周期的平均）为 5.874 比特。线路本身是由种子经标准库分布抽取的，因此跨平台时应比较系综统计量，而不是单个种子。完整设置：16 个格点，65535 次抽取，种子 4100–4179（``run_studies.sh ... diffusion``），另有奇数子层和开链的对照（``odd``、``open``）。``magicq_charge_mode``\ （精确）以差为 0 复现 ``charge-kernel.csv``。

多体态的混态见证量（Haug 和 Tarabunga）
---------------------------------------

来源：arXiv:2504.18098v1（npj Quantum Inf., doi:10.1038/s41534-026-01189-z），Figs. 2(a) 和 4。数值以奈特为单位。

10 格点 Ising 基态左侧各块的精确复本见证量（DMRG，键维上限 4）：

.. code-block:: sh

   ./build/magicq_mixed_prefix 10 1 4 1e-13 10 replica > prefix.csv
   python3 docs/snippets/compare_csv.py prefix.csv applications/data/mixed-prefix03.csv \
     n=10 h=1 cap=4 method=replica

预期结果：10 行，在 Apple M4 上最大差为 0。20 格点链中 12 格点块的采样见证量（4096 个样本，种子 15931，约一秒）：

.. code-block:: sh

   ./build/magicq_mixed_prefix 20 1 10 1e-14 12 sample 4096 15931

程序打印 :math:`W_2 = 2.558` 及其 95 % 区间 [2.154, 3.248]，以及直接缩并的结果 2.571。归档的 80 格点运行使用相同的块和种子，得到 2.494 [2.076, 3.225]，对应的直接缩并值为 2.511（``mixed-sampling03.csv``）。

对于 Fig. 4(a)，``python3 applications/plots/summarize_referee.py critical`` 重新计算归档的 80 格点、键维上限 10 的前缀曲线与数字化的已发表曲线之间的比较：80 个块上的 RMS 差为 :math:`4.2\times10^{-5}` 奈特，而键维上限 8 时为 :math:`2.6\times10^{-3}`。这是在图形精度上与一幅图的一致，而不是收敛的精确结果。

含噪线路：``magicq_noisy_witness`` 演化一个混态 MPO，并在每个深度上与稠密密度矩阵进行核对。

.. code-block:: sh

   ./build/magicq_noisy_witness 4 120 .002 14701 open

``dense_check_error_nats`` 列始终低于 :math:`3\times10^{-15}`，输出与归档行一致（``mixed-noisy-open03.csv``，``n=4 p=0.002 seed=14701``）。``referee-layouts03.csv`` 中的十六种线路布局均未复现 Fig. 2(a) 中已发表的上升。

矩阵乘积态的 Pauli 采样（Lami 和 Collura）
------------------------------------------

来源：arXiv:2303.05536v2，Fig. 4。数值以奈特为单位。

.. code-block:: sh

   ./build/magicq_mps_magic phase 10 0.25 2000 64 1e-14 9029 10
   ./build/magicq_tn_control ising 14 1 32 1e-12 9410
   ./build/magicq_mps_magic ising 14 1 2000 32 1e-12 9410

* 相位态，10 个格点，2000 个样本：:math:`M_2 = 0.28588 \pm 0.00274`，对比 ``exact_m2`` 列中的精确值 0.287682（:math:`\ln 4/3`）。
* ``magicq_tn_control``\ （约 5 s）将 14 格点 Ising 链的 DMRG 基态与一个独立的参考结果比较：保真度 0.99999999999556，:math:`M_2` = 0.2823100849（参考）和 0.2823100897（DMRG）。它在 Apple M4 上精确复现 ``tn-ising-control03.csv``，与 AMD 上的运行（``tn-ising-control-amd03.csv``）相符至 :math:`10^{-11}`。
* 用 2000 个样本得到该态的采样 :math:`M_2` 为 0.28655 ± 0.00263；归档运行使用 :math:`10^4` 个样本，得到 0.28439 ± 0.00123（``tn-ising03.csv``）。

复本缩并与精确对角化的比较（Haug 和 Piroli）
--------------------------------------------

来源：arXiv:2207.13076v3，Fig. 4。数值以奈特为单位。

.. code-block:: sh

   ./build/magicq_replica_ising 12 1.0 > replica.csv
   python3 docs/snippets/compare_csv.py replica.csv applications/data/replica-ising03.csv n=12 h=1

约 2 s。相对精确对角化的绝对误差从键维上限 2 时的 :math:`3.6\times10^{-3}` 降到上限 4 时的 :math:`1.1\times10^{-5}` 和上限 8 时的 :math:`2.2\times10^{-7}`。比较脚本打印的最大差：在 Apple M4 上与归档行相比为 0，与 ``replica-ising-amd03.csv`` 相比为 :math:`3\times10^{-14}`。

一次性完成全部归档比较
----------------------

``python3 applications/plots/compare03.py`` 从归档的 CSV 重新计算 ``comparison03.csv``\ （95 项比较），``summarize_referee.py critical`` 则重写两个 ``referee-critical-*`` 汇总文件。两者都逐字节地重新生成随仓库分发的文件，因此运行之后 ``git status --short applications/data`` 不打印任何内容。

局限
----

* 快速运行使用的格点、样本、种子或层数少于归档系综。它们检验的是代码路径和精确量，而不是已发表的曲线。
* 使用标准库分布的采样程序在 libstdc++ 和 libc++ 下给出不同的抽样。应在其标准误差范围内比较它们。
* 截断值只在归档的键维上限检验彼此一致的范围内得到支持；少数几个键维上限并不能界定无上限的结果。
* 数字化参考值只支持绘图精度上的一致。
* ``hpc/`` 中的 Slurm 脚本使用特定计算中心的分区和模块。
