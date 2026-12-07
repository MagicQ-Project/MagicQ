密度矩阵
========

.. magicq-lesson:: density

.. code-block:: text
   :caption: 输出（精确）

   P(0)=0.5  rho01=0.5  purity=1  <X>=1
   P(0)=0.5  rho01=0  purity=0.5  <X>=0
   pair purity=1  half purity=0.5  half <Z>=0

``Density::pure`` 和 ``Density::mixture`` 分别构造 :math:`|+\rangle\langle+|` 以及
:math:`|0\rangle` 与 :math:`|1\rangle` 的等权混合。两者都给出 :math:`P(0) = 1/2`。只有纯态具有非对角元
:math:`\rho_{01} = 1/2`、纯度 :math:`\operatorname{tr}\rho^2 = 1` 和
:math:`\langle X\rangle = 1`。``elements()`` 按行优先顺序返回矩阵，因此下标 1 处的元素就是
:math:`\rho_{01}`。

``reduced(keep)`` 对所有未列出的量子比特求偏迹。Bell 对的一半处于最大混合态：纯度为
1/2，:math:`\langle Z\rangle = 0`，尽管整个 Bell 对是纯态。
