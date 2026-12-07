态矢量与比特顺序
================

.. magicq-lesson:: states

.. code-block:: text
   :caption: 输出（最后一行为采样）

   P(0)=0.5  P(1)=0.5  <X>=1
   P(0)=0.5  P(1)=0.5  <X>=-1
   index 5: <Z> on q0, q1, q2 = -1 1 -1
   1000 shots on |+>: 486 ones

``State`` 接受归一化的振幅；``|+⟩`` 与 ``|−⟩`` 在计算基上的概率相同，而
:math:`\langle X\rangle` 相反。量子比特 0 是基矢下标的最低有效位：``State::basis(3, 5)``
按从量子比特 2 到量子比特 0 的顺序读作 :math:`|101\rangle`，因此量子比特 0 和 2 处于
:math:`|1\rangle`，给出 :math:`\langle Z\rangle = -1`。Z 掩码 1、2 和 4 分别选中量子比特
0、1 和 2。

``sample_basis(shots, seed)`` 返回基矢下标。结果为 1 的次数服从均值 500、标准差 15.8
的二项分布；486 只是其中一次抽样。换用另一个 C++ 标准库，同一种子可能打印出不同的计数。
