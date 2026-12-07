长混合链的采样见证量
==============================

见证量：Haug 和 Tarabunga，
doi:10.1038/s41534-026-01189-z。Pauli MPS 的条件 Born 采样：Ferris 和
Vidal，doi:10.1103/PhysRevB.85.165146；Tarabunga 等，
doi:10.1103/PhysRevLett.133.010601。

.. magicq-lesson:: sampled_witness

.. code-block:: text
   :caption: 输出（采样，种子 18409）

   four-site purity 0.852181
   sampled W2 1.272450 bits
   95% interval [1.222410, 1.324290] bits
   exact W2 1.265172 bits

这条链有 32 个格点，每个格点是带 4 % 退极化噪声的 :math:`T|+\rangle` 态，CNOT 只作用在前四个
格点内部。``sample_witness2(samples, seed, prefix)`` 估计长度为 ``prefix`` 的左侧块的
:math:`W_2`：纯度精确缩并得到，而 Pauli 期望值平方的平均值则由直接从混合 MPO 中抽取的
独立 Pauli 串来估计。

参照值是精确的，因为 :math:`W_2` 对四个独立的含噪量子比特可加，而 CNOT 只在块内置换
Pauli 串：:math:`4\,W_2(p = 0.04) = 1.265172` 比特。它落在 Hoeffding 区间之内，否则程序会
抛出异常。``standard_error_bits`` 是用 delta 方法得到的误差；``lower_95_bits`` 和
``upper_95_bits`` 是有限样本界，无需对分布作任何假设即成立。
