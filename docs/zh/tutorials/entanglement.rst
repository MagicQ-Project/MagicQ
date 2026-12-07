两量子比特的纠缠与非稳定子性
========================================

混合正则形式下的 Schmidt 分解：Schollwöck，
doi:10.1016/j.aop.2010.09.012。稳定子 Rényi 熵：Leone 等，
doi:10.1103/PhysRevLett.128.050402。

.. magicq-lesson:: entanglement

.. code-block:: text
   :caption: 输出（精确）

   Bell pair: 1.000000 entanglement bits, 0.000000 magic bits
   Product T: 0.000000 entanglement bits, 0.415037 magic bits
   Mixed qubit: 1.000000 entropy bits

纠缠与非稳定子性（magic）是相互独立的资源。Bell 对是最大纠缠态，同时也是稳定子态；
:math:`T|+\rangle|0\rangle` 则是具有 magic 的乘积态。

``MPS::entanglement_entropy(prefix)`` 给出前 ``prefix`` 个格点的 von Neumann 熵（单位为比特），
由该切口处的 Schmidt 系数读出。``MPO::pure(pair).replica_moments().sre2`` 通过整数复本缩并，
直接从 MPS 计算 :math:`M_2`。程序打印 :math:`\max(0, M_2)`，只是为了掩盖 Bell 对那一行中
量级为 :math:`10^{-16}` 的舍入误差；库本身从不裁剪数值。``Density::von_neumann_entropy``
对最大混合的量子比特给出 1 比特。
