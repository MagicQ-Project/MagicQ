见证量的阶与过滤见证量
========================================

见证量的定义见 Haug 和 Tarabunga，doi:10.1038/s41534-026-01189-z，附录 C。

.. magicq-lesson:: filtered_witness

.. code-block:: text
   :caption: 输出（精确）

   0.500000  0.183563  0.356144 bits
   1.000000  0.068896  0.356144 bits
   2.000000  -0.127706  0.356144 bits
   3.000000  -0.261550  0.356144 bits
   The maximally mixed state has no nonidentity Pauli weight.

``PauliDensity`` 以 :math:`4^N` 个实 Pauli 系数 :math:`\operatorname{tr}(\rho P)`
存储混合态。线路和退极化噪声直接作用于这些系数，因此上面的态与 :doc:`first`
中的相同，都是经过 20 % 退极化的 :math:`T|+\rangle`。

``mixed_witnesses(rho, orders)`` 在一次 Pauli 遍历中计算所有请求的阶
:math:`\alpha \ge 1/2`，并返回阶数、经纯度修正的熵、见证量和过滤见证量。2 阶重现了
:math:`W_2 = -0.127706`。对同一个态，1/2 阶和 1 阶的值为正，因此在 :math:`W_2`
无法判定的情形下，它们仍能证明存在非稳定子性（magic）。

过滤见证量去掉了恒等项。对这个态，非恒等权重在 X 与 Y 之间均分，这一平坦分布对每个阶都给出相同的值。完全退极化之后只剩下恒等项，``filtered_witness``
为空（不含值的 ``std::optional``）。
