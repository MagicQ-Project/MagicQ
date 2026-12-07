混合态的 Bell magic
==============================

定义见 Haug 和 Kim，PRX Quantum 4, 010301 (2023)，doi:10.1103/PRXQuantum.4.010301，
式 (8) 和式 (9)。

.. magicq-lesson:: mixed_bell

.. code-block:: text
   :caption: 输出（精确）

   state  purity  B  B_m  B_am(bits)  log2_R
   T  1.000000  0.500000  0.500000  1.000000  0.500000
   noisy T  0.820000  0.647600  0.475907  0.932106  0.178072
   3:1 Z mixture  0.625000  0.717773  0.277500  0.468931  0.000000
   maximally mixed  0.500000  0.750000  0.000000  0.000000  0.000000

Bell magic 是一个双拷贝统计量：:math:`B` 等于在 :math:`\rho\otimes\rho` 上做 Bell 测量时
得到反对易结果的概率的两倍，其可加形式为 :math:`-\log_2(1-B)`。``mixed_bell_magic``
返回未经修正的值、经纯度修正的 :math:`B_m` 和 :math:`B_{a,m}`，以及纯度。

鲁棒性一列是参照标准。:math:`|0\rangle` 与 :math:`|1\rangle` 按 3:1 构成的混合态是稳定子态的
混合（:math:`\log_2 R = 0`），然而 :math:`B_m = 0.2775`。修正后的 Bell magic 在归一化的
稳定子码投影算符（例如最大混合态）上为零，但并非在所有稳定子混合态上都为零，因此正值并不能
证明混合态具有非稳定子性（magic）。
