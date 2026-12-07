门与线路
========

.. magicq-lesson:: circuits

.. code-block:: text
   :caption: 输出（shots 一行为采样）

   amplitudes: 0.707107 0 0 0.707107
   ZZ=1  XX=1  YY=-1
   shots 00, 01, 10, 11: 514 0 0 486
   hand-written CNOT differs by 0

先执行 ``h(0)`` 再执行 ``cnot(0, 1)``，把 :math:`|00\rangle` 变为 Bell 态
:math:`(|00\rangle+|11\rangle)/\sqrt 2`。掩码 ``(0, 3)``、``(3, 0)`` 和 ``(3, 3)`` 分别是
:math:`ZZ`、:math:`XX` 和 :math:`YY`，取值为 :math:`+1, +1, -1`。测量结果只出现 00 和
11。

任意幺正变换都可以作为 ``Gate`` 加入线路：一个格点列表加一个行优先存储的矩阵。列表中的第一个格点对应矩阵下标的低位。对
``{0, 1}``，局部下标为 :math:`b_0 + 2b_1`，因此以 0 为控制位的 CNOT 交换第 1
行（:math:`b_0=1, b_1=0`）与第 3 行。手写的门与 ``cnot`` 完全一致。
