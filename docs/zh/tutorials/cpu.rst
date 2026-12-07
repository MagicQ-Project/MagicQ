CPU 工作线程
====================

.. magicq-lesson:: cpu

.. code-block:: text
   :caption: Apple M4 上的输出（计时因机器而异）

   n=8  M2=6.02007  threads change M2 by 2.66454e-15
      median ms: 1 thread 0.409375, 4 threads 0.163541, fastest: 4
   n=10  M2=8.00544  threads change M2 by 1.95399e-14
      median ms: 1 thread 2.45904, 4 threads 1.07, fastest: 4
   n=12  M2=10.0018  threads change M2 by 1.59872e-14
      median ms: 1 thread 35.9939, 4 threads 14.2896, fastest: 4

测试态直接取 64 位随机数生成器的原始输出，因此振幅和 :math:`M_2` 的值在所有平台上都相同。
稠密内核把工作线程数作为 ``moments`` 和 ``fourth_moment`` 的最后一个参数。改变线程数会
改变浮点求和的顺序，使 :math:`M_2` 变化约 :math:`10^{-14}`。

``threads = 0`` 自动选择线程数：不超过八个量子比特的寄存器只用一个工作线程，且线程数从不
超过硬件、亲和性掩码或 Slurm 分配所允许的数目。这条规则是一种保护措施，而非最优选择。
``tune_threads(state, candidates)`` 对实际调用计时（默认取五轮的中位数），并报告最快的
候选值；计时行因机器而异。
