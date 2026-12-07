噪声信道
========

.. magicq-lesson:: noise

.. code-block:: text
   :caption: 输出（精确）

   clean        X=0.707107  Y=0.707107  Z=0  purity=1
   depolarize   X=0.565685  Y=0.565685  Z=0  purity=0.82
   dephase      X=0.565685  Y=0.565685  Z=0  purity=0.82
   damp         X=0.632456  Y=0.632456  Z=0.2  purity=0.92
   bit flip     X=0.707107  Y=0.424264  Z=0  purity=0.84

每个信道都以强度 :math:`p = 0.2` 原地作用于一个量子比特。:math:`T|+\rangle` 的 Bloch
矢量为 :math:`(1, 1, 0)/\sqrt 2`，单个量子比特的纯度为 :math:`(1 + |r|^2)/2`。

* ``depolarize(q, p)`` 把三个分量都乘以 :math:`1-p`。
* ``dephase(q, p)`` 把 X 和 Y 乘以 :math:`1-p`；Z 不变。
* ``amplitude_damp(q, p)`` 把布居从 :math:`|1\rangle` 转移到 :math:`|0\rangle`：X 和 Y
  乘以 :math:`\sqrt{1-p} = 0.894`，Z 变为 :math:`(1-p)Z + p = 0.2`。
* ``apply_kraus(sites, ops)`` 施加由行优先 Kraus 算符给出的任意信道。这里
  :math:`K_0 = \sqrt{1-p}\,I` 与 :math:`K_1 = \sqrt p\,X` 构成比特翻转信道，它保持 X
  不变，并把 Y 和 Z 乘以 :math:`1-2p = 0.6`。

退极化与退相位在这里给出相同的数值，仅仅是因为 :math:`Z = 0`。
