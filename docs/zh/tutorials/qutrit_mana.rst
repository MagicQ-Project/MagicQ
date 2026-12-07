三能级系统（qutrit）的 mana
========================================

定义与 Strange 态：Veitch 等，New J. Phys. 16, 013009 (2014)，
doi:10.1088/1367-2630/16/1/013009。

.. magicq-lesson:: qutrit_mana

.. code-block:: text
   :caption: 输出（精确）

   one Strange qutrit: 0.736966 bits
   two independent copies: 1.473931 bits
   one qutrit, 25% white noise: 0.530515 bits

对奇数维，Gross Wigner 函数 :math:`W_\rho(u)` 是一个准概率分布，mana 定义为
:math:`\log_2\sum_u |W_\rho(u)|`。Wigner 函数非负的态的 mana 为零。Strange 态
:math:`(|1\rangle - |2\rangle)/\sqrt 2` 的 mana 为 :math:`\log_2(5/3) = 0.736966`；
mana 具有可加性，因此两个拷贝给出两倍的值。

``mana_qutrit_state`` 接受 :math:`m` 个 qutrit 的归一化振幅，以 :math:`O(3^m)` 的临时内存
流式计算 Wigner 函数，而不构造密度矩阵。``mana_qutrit`` 接受按行主序存储的密度矩阵，这里是
:math:`0.75\,|S\rangle\langle S| + 0.25\,I/3`。
