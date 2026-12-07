快速入门
========

两个简短的程序，各有 C++ 和 Python 版本，以及 MagicQ 对输入何时复制、何时借用的规则。C++ 代码直接
取自教程各课，由 CTest 构建并运行。``docs/snippets`` 中的 Python 脚本在每次构建文档时运行，页面上的
输出就是它们在该次构建中打印的结果。请先按 :doc:`install` 构建或安装 MagicQ。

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

后续内容
--------

* :doc:`tutorials/index`：十八课，从态与线路讲到混合态见证量、qutrit、张量网络和多线程。
* :doc:`physics` 与 :doc:`performance`：重现物理结果与计时结果的命令，包括带种子的快速运行和完整设置。
* :doc:`../api/cpp/index` 与 :doc:`../api/python`：全部公开声明。
