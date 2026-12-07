第一个计算
==========

本程序制备单量子比特魔术态 :math:`T|+\rangle`，测量它的二阶稳定子 Rényi 熵，再加入
20 % 的退极化噪声，并计算两个混合态量。

.. magicq-lesson:: first

.. code-block:: text
   :caption: 输出（精确）

   <X>      = 0.707107
   M2       = 0.415037 bits
   log2 RoM = 0.178072
   W2       = -0.127706 bits

``Circuit`` 用来收集门；每个门方法都返回线路本身，因此调用可以链式书写，``apply``
则原地修改态。``pauli_expectation(psi, x, z)`` 接受 Pauli 串的 X 与 Z 比特掩码，因此
``(1, 0)`` 对应 :math:`\langle X\rangle`。

``moments(psi).sre2`` 是以比特为单位的二阶稳定子 Rényi 熵，

.. math::

   M_2 = -\log_2 \Big( 2^{-N} \sum_P \langle P\rangle^4 \Big).

对 :math:`T|+\rangle`，:math:`I, X, Y, Z` 的期望值为
:math:`1, 2^{-1/2}, 2^{-1/2}, 0`，因此求和结果为 :math:`3/2`，:math:`M_2 = \log_2(4/3) = 0.415037`。

``rho.depolarize(0, p)`` 实现映射 :math:`\rho \mapsto (1-p)\rho + p\,I/2`，把 Bloch
矢量 :math:`r` 缩小为原来的 :math:`1-p` 倍。对单个量子比特，魔术鲁棒性（robustness of
magic）为 :math:`\max(1, |r_x|+|r_y|+|r_z|) = 0.8\sqrt 2`，其对数 0.178072
为正：含噪态仍具有非稳定子性（magic）。见证量

.. math::

   W_2 = \log_2 \frac{P^3}{F}, \qquad P = \operatorname{tr}\rho^2, \qquad
   F = 2^{-N} \sum_P \operatorname{tr}(\rho P)^4,

在纯态上等于 :math:`M_2`。:math:`W_2` 为正即证明存在非稳定子性；若像这里一样为负，则不能得出任何结论。对噪声强度的扫描见
:doc:`mixedmagic`。
