矩阵乘积态与采样的稳定子 Rényi 熵
==================================================

.. magicq-lesson:: mps

.. code-block:: text
   :caption: 输出（以 seed 开头的行为采样结果）

   cap 1: discarded 0.5, one-site purity 1
   cap 2: discarded 0, one-site purity 0.5
   32 sites: largest bond 2, discarded 0
   seed 1: M2 = 0.423236 +/- 0.0108156  95% interval [0.365652, 0.483214]
   seed 2: M2 = 0.401158 +/- 0.0106484  95% interval [0.344432, 0.460207]
   seed 3: M2 = 0.430995 +/- 0.0108696  95% interval [0.373107, 0.491304]
   replica M2 = 0.415037

``MPS::apply(circuit, {max_bond, cutoff})`` 用截断 SVD 作用各个门。``cutoff`` 限定被舍弃的
奇异值平方权重的相对大小，``max_bond`` 为键维数设定上限（零表示不设上限）。键维上限为 1 时，
Bell 对被强制变成乘积态：一半的权重被舍弃，单格点纯度错误地等于 1。上限为 2 时没有任何损失。
``EvolutionInfo::discarded_weight_sum`` 把各次局部截断的舍弃权重相加；它是诊断量，
不是全局误差界。

32 个格点的链 :math:`(|0\cdots0\rangle + e^{i\pi/4}|1\cdots1\rangle)/\sqrt 2` 若用稠密表示需要
:math:`2^{32}` 个振幅，但它的键维数只有 2。它是 :math:`T|+\rangle|0\rangle^{\otimes 31}` 在
Clifford 变换下的像，因此 :math:`M_2 = \log_2(4/3)`。

``sample_sre2(samples, seed)`` 从矩阵乘积态（MPS）中抽取 Pauli 串，返回点估计、其标准误差，
以及不依赖于分布的 Hoeffding 95 % 区间。三个种子的结果围绕精确值散布，幅度约为一个标准误差，
而精确值落在每一个区间之内。``MPO::pure(psi).replica_moments()`` 通过整数复本缩并给出精确值；
其代价随键维数急剧增长，而采样的代价随样本数增长。
