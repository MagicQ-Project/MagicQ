链上的子系统见证量
==============================

子系统见证量：Haug 和 Tarabunga，
doi:10.1038/s41534-026-01189-z。本页的数值以比特为单位；该论文中的多体研究使用自然对数。

.. magicq-lesson:: block_witness

.. code-block:: text
   :caption: 输出（精确）

   length 1: purity 1.000000, W2 0.415037 bits
   length 2: purity 0.500000, W2 -1.584963 bits
   length 3: purity 1.000000, W2 0.415037 bits
   two-qubit robustness 1.414214

三格点态是格点 0 上的 :math:`T|+\rangle` 与格点 1、2 上的 Bell 对的直积。
``MPO::prefix_moments()`` 一次扫描即返回所有左侧块（长度从 1 到 :math:`N`）的矩。

长度为 2 的块是 :math:`T|+\rangle` 与一个最大混合量子比特的直积。其纯度为 1/2，
:math:`W_2 = \log_2(4/3) - 2 = -1.584963`：见证量减去了两倍的 Rényi-2 熵，而与格点 2 之间的
纠缠超过了非稳定子性（magic）。同一块的魔术鲁棒性为 :math:`\sqrt 2`，即单独
:math:`T|+\rangle` 的值，因为最大混合的量子比特是自由态。若任一数值偏离这些闭式结果，
程序会抛出异常。
