快速入门
========

用 CPU 就能完成下面的计算。Python 用户先安装软件包，C++ 用户按
:doc:`install` 构建示例。选择下方标签可切换编程语言。

.. code-block:: bash

   python -m pip install magicq==0.7.0

如需计算子系统矩或区间投影，请 :ref:`从源码安装 0.8.0 <zh-source>`。

浏览器中直接运行的案例见 :doc:`gallery`。Python 简洁求解接口见 :doc:`frontend`。

含噪的 T 态
-----------

:math:`T|+\rangle` 是标准的单量子比特魔术态。程序先计算它的二阶稳定子 Rényi 熵 :math:`M_2`，
再混入 20 % 的退极化噪声，计算两个混合态量：精确的魔术鲁棒性（robustness of magic）和二阶见证量
:math:`W_2`。

.. tab-set::
   :sync-group: lang

   .. tab-item:: C++
      :sync: cpp

      .. literalinclude:: /../examples/tutorials/first.cpp
         :language: cpp
         :caption: examples/tutorials/first.cpp

      .. code-block:: sh

         ./build/magicq_lesson_first

   .. tab-item:: Python
      :sync: python

      .. magicq-python-run:: /snippets/first.py
         :caption: docs/snippets/first.py

四个数都是精确值，两种语言打印的位数完全相同。

* :math:`\langle X\rangle = \cos(\pi/4) = 0.707107`。量子比特 0 是最低有效位；
  ``pauli_expectation(psi, 1, 0)`` 的两个参数是 Pauli 串的 X 与 Z 位掩码。
* :math:`T|+\rangle` 的 :math:`M_2 = \log_2(4/3) = 0.415037` 比特；任何稳定子态的 :math:`M_2`
  都为零。
* 含噪态的魔术鲁棒性大于 1（以 2 为底的对数为 0.178072 > 0），所以它仍然具有非稳定子性。
* :math:`W_2 < 0`。见证量只有为正时才能证明 magic，所以这里它不给出结论。对这个信道，噪声强度
  :math:`p \approx 0.157` 以下 :math:`W_2` 为正，而鲁棒性在 :math:`p = 1 - 1/\sqrt{2} \approx 0.293`
  之前一直大于 1。:doc:`tutorials/mixedmagic` 一课扫描了噪声强度。

.. _zh-regions:

双比特中的魔性
----------------------

本例需要 :ref:`MagicQ 0.8.0 <zh-source>`。用 CNOT 门将 T 态的相位编码到两个比特上，
再对每个比特独立施加退极化噪声。选择噪声概率 ``p``，使末态纯度与 :ref:`zh-placement` 中
:math:`a=0.84` 的交错加噪线路一致。用支集表可以直接计算末端加噪后的矩。
下面还构造密度矩阵，以便核对结果并计算偶宇称投影。

.. magicq-python-run:: /snippets/regions.py

每行对应一个左闭右开区间 ``[start, stop)``。两个单比特约化态都是最大混态。
对整个区间 ``[0, 2)``，二阶见证量虽为负，投影余量却为正，足以证明该态有魔性。
余量非正时，这项检验无法给出结论。

32 量子比特的矩阵乘积态
-----------------------

32 个量子比特的稠密态有 :math:`2^{32}` 个振幅；写成矩阵乘积态（MPS）时，同一线路只需要键维数 2。
CNOT 链是 Clifford 线路，不改变稳定子熵，因此精确的 :math:`M_2` 仍是 0.415037 比特。程序把
Pauli 采样估计（2000 个样本，种子 1）与精确的复本缩并结果相比较。

.. tab-set::
   :sync-group: lang

   .. tab-item:: C++
      :sync: cpp

      .. literalinclude:: /../examples/tutorials/mps.cpp
         :language: cpp
         :start-at: const unsigned n = 32;
         :end-at: replica_moments
         :dedent: 4
         :caption: examples/tutorials/mps.cpp 节选

      .. code-block:: sh

         ./build/magicq_lesson_mps

   .. tab-item:: Python
      :sync: python

      .. magicq-python-run:: /snippets/mps.py
         :caption: docs/snippets/mps.py

``sample_sre2`` 返回估计值、标准误差和 95 % Hoeffding 区间。上面这次运行的区间包含精确值。Hoeffding
区间是保守的：预计至多二十个区间中有一个不包含真值。Pauli 采样器使用 64 位随机数发生器的原始输出，
因此同一种子在 C++ 和 Python 中、在任何 C++ 标准库下抽样都相同。``replica_moments`` 精确缩并复本
MPO，开销与量子比特数成线性关系，与键维数成多项式关系。

输入：复制还是借用
------------------

.. tab-set::
   :sync-group: lang

   .. tab-item:: C++
      :sync: cpp

      ``State``、``Density``、``MPS``、``MPO`` 和 ``OperatorMPO`` 拥有自己的数据。它们的构造函数以及
      ``Density::from_matrix`` 按值接收 ``std::vector``：``State psi(v)`` 复制 ``v``，
      ``State psi(std::move(v))`` 直接接管其缓冲区而不复制。``State::amplitudes()`` 返回所存向量的
      ``const`` 引用，在该态存在期间有效。``moments(psi)`` 等函数按 ``const`` 引用接收参数，只在调用
      期间读取它们。

   .. tab-item:: Python
      :sync: python

      所有构造函数（``State(...)``、``Density.from_matrix(...)``、``MPS(...)``、``MPO(...)`` 等）
      都把 NumPy 输入复制到 MagicQ 自己的存储中，``State.amplitudes()`` 等访问函数返回新的数组。
      ``moments(array)`` 与 ``fourth_moment(array)`` 是例外：它们借用 complex128 向量（纯态）或方阵
      （密度矩阵），原地读取。借用从不做类型转换，因此其他 dtype 或非连续数组会引发
      ``TypeError``。调用返回之前，不要从其他线程写入被借用的数组。

      .. magicq-python-run:: /snippets/numpy_inputs.py
         :caption: docs/snippets/numpy_inputs.py

自旋链演化
------------------

以下示例需要 MagicQ 0.2.0 或更高版本。两种算法都从同一个 Néel 态出发。将步长减半、步数翻倍，在相同终点比较中心两格的见证量。再单独增大键维上限检查收敛。仅凭能量守恒无法判断结果是否准确。

.. code-block:: python

   import magicq as mq

   psi = mq.MPS.product("01" * 6)
   h = mq.OperatorMPO.xxz(12)
   for run in (mq.tdvp(h, psi, dt=0.025, steps=8),
               mq.tebd_xxz(psi, dt=0.025, steps=8)):
       rho = run.state.reduced([5, 6])
       print(run.times[-1], mq.moments(rho).witness2)

电荷分块与方格晶格
--------------------------------------------

从二进制乘积态出发，XXZ 演化按键左侧的占据数分块。所有扇区共用一个键维上限。
相邻半步合并执行。返回时会展开成普通 MPS，估算内存时应计入这一步。

有限方格采用开放边界和局部奇异值截断。损失之和依赖张量规范。请在相同终点分别增大键维、
减半步长，测量时另行增大边界键维。下面的无限晶格是独立的静态例子，只支持单格点实张量，
要求方格旋转和镜像对称，虚拟键维不超过三，轴顺序为上、左、下、右、物理。
CTMRG 同时检查角谱和局部 X、Z 的变化。收敛后仍需增大环境键维复核。

.. code-block:: python

   import magicq as mq

   chain = mq.tebd_u1("01" * 16, dt=0.125, steps=24, truncation=mq.Truncation(128, 1e-12))
   print("Peak bond and largest charge block", chain.largest_bond, chain.largest_sector)
   print("Central witness", mq.moments(chain.state.reduced([15, 16])).witness2)

   grid = mq.PEPS.product(4, 4, "01011010" * 2)
   for cap in (2, 3):
       evolved = mq.tebd_2d(grid, dt=0.05, steps=4, max_bond=cap)
       z = evolved.state.boundary_pauli("I" * 10 + "Z" + "I" * 5, max_bond=8)
       print("PEPS bond cap", cap, "central Z", z.value.real)

   # This is a separate, infinite, static Ising wave function.
   infinite = mq.IPEPS.ising(coupling=0.43, field=0.005)
   for chi in (8, 16, 32):
       result = infinite.ctmrg(chi=chi, iterations=200, tolerance=1e-10)
       print("Environment", chi, "converged", result.converged, "Z", result.z)

电荷扇区与周期晶胞
-----------------------------------

开边界 XXZ 链中，初态里 1 的个数决定电荷扇区。DMRG 搜索该扇区的基态，
双格点 TDVP 从输入直积态出发演化。检查扫描收敛标志和能量漂移，再增大键维、减小步长复算。

有限网格的 **boundary_u1** 用稀疏边界精确收缩 I/Z 算符串。按行优先顺序为每个格点
的下、右虚腿提供整数电荷列表。每个格点的非零元素须满足
:math:`s+q_d+q_r-q_u-q_l` 为该格点的常数。上、左外部输入电荷取零。
边界条目数仍可能随宽度指数增长。

周期晶胞接受按上、左、下、右、物理指标排列的复数张量。
晶胞 Full Update 在外围虚腿取迹的局部区域内拟合 XXZ 门，有限版本使用整张开边界网络。
两者都返回新状态。局部拟合误差不能代表全局精度。请分别增大外围层数、边界键维和区域半径。
半径方向的稳定不能保证键维收敛。下例使用边界 MPS，方向性 CTMRG 见下一节。

.. code-block:: python

   import numpy as np

   import magicq as mq

   bits = "01" * 8
   ground = mq.dmrg_u1(bits)
   print("Energy", ground.sweep_energies[-1], "converged", ground.sweep_converged)
   run = mq.tdvp_u1(bits, 0.05, 8)
   print("Energy drift", run.energies[-1] - run.energies[0])

   grid = mq.PEPS.product(2, 2, "0110")
   labels = [[0]] * 4
   print("Parity", grid.boundary_u1("ZZZZ", labels, labels))
   finite = mq.full_update(grid, 0, 1, 0.1, max_bond=2)
   print("Finite error", finite.final_error)

   rng = np.random.default_rng(17)
   shape = (2, 2, 2, 2, 2)
   sites = [rng.normal(size=shape) + 1j * rng.normal(size=shape) for _ in range(4)]
   cell = mq.UnitCellIPEPS(2, 2, sites)
   for padding in (1, 2):
       update = mq.full_update_cell(cell, 0, 1, 0.1, padding=padding)
       print("Padding", padding, "local error", update.initial_error, update.final_error)
       for chi in (4, 8):
           m = update.state.observe(0, 0, chi=chi, iterations=6)
           print("Boundary", chi, "Z", m.z, "residual", m.residual, "converged", m.converged)

无限环境
--------

使用 **UnitCellIPEPS.ctmrg_all** 只求解一次环境即可测量整个晶胞。每个格点周围有四个角张量和
四个边张量。每轮扫描从四个方向各吸收一层，同一截断面两侧的投影由同一次奇异值分解得到。
**residual** 是所有归一化角谱变化量的最大值。双层虚键用厄米基表示，实数收缩仍保留复数张量的相位信息。

**full_update_infinite** 在此环境中优化一对格点。格点编号按行排列，第二个格点必须是第一个的右邻居
或下邻居，可以跨晶胞边界，两者的胞内编号必须不同。门为自旋二分之一、交换系数为一的 XXZ 实时间演化门。
更新保持原键维。有限环境键维下，无限环境仍是近似。局部拟合时固定外围，只改变选中的两个张量。
新晶胞平移重复后，其他副本也随之更新。下一次调用将重新计算环境。

先检查输入环境的 **environment_converged**，再检查交替最小二乘的 **converged**。
**metric_correction** 是把归一化键度量投影到半正定矩阵后，改变量与原矩阵的 Frobenius 范数之比。
修正量大时请增大环境键维复算。初末误差只衡量该度量下的局部拟合。请重新计算更新后的观测量，
并检查对环境键维的敏感性。下例中环境键维从 8 增至 16，最终拟合误差变化很小，但更新后的 Z 仍相差约 0.00013。

.. code-block:: python

   import numpy as np

   import magicq as mq

   rng = np.random.default_rng(75)
   shape = (2, 2, 2, 2, 2)  # up, left, down, right, spin
   tensors = [rng.normal(size=shape) + 1j * rng.normal(size=shape) for _ in range(4)]
   cell = mq.UnitCellIPEPS(2, 2, tensors)
   for chi in (8, 16):
       moments = cell.ctmrg_all(chi=chi)
       if not all(m.converged for m in moments):
           raise RuntimeError("Check the CTM residuals and increase iterations or chi.")
       # The right neighbour of site 1 is site 0 in the next copy of the cell.
       gate = mq.full_update_infinite(cell, 1, 0, dt=0.1, chi=chi, sweeps=16)
       if not (gate.environment_converged and gate.converged):
           raise RuntimeError("Check the CTM and ALS tolerances separately.")
       after = gate.state.ctmrg(0, 0, chi=chi)
       if not after.converged:
           raise RuntimeError("Increase the post-gate CTM sweep budget.")
       print("chi", chi, "Z before and after", moments[0].z, after.z)
       print("Fit errors", gate.initial_error, gate.final_error, "correction", gate.metric_correction)

不同局域维数的晶胞
--------------------------------

此示例需要 MagicQ 0.2.0 或更高版本。共享键能容纳两个施密特值。三能级粒子的中间能级始终为空，预期布居依次为 0.5、0、0.5。对于一般晶胞，请检查最小本征值，并增大环境维数复算。返回的密度矩阵已厄米化且迹为一，负本征值原样保留。

.. literalinclude:: ../../python/examples/qudit.py
   :language: python
   :start-at: import numpy

后续内容
--------

* :doc:`tutorials/index`：十八课，从态与线路讲到混合态见证量、qutrit、张量网络和多线程。
* :doc:`physics` 与 :doc:`performance`：重现物理结果与计时结果的命令，包括带种子的快速运行和完整设置。
* :doc:`../api/cpp/index` 与 :doc:`../api/python`：全部公开声明。
