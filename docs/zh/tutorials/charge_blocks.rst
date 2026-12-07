块的电荷不对称性
==============================

纠缠不对称性：Ares、Murciano 和 Calabrese，
doi:10.1038/s41467-023-37747-8。

.. magicq-lesson:: charge_blocks

.. code-block:: text
   :caption: 输出（精确）

   1 sites   0.6931471806 nats   exact 0.6931471806
   2 sites   0.980829253 nats   exact 0.980829253
   16 sites   1.966470534 nats   exact 1.966470534
   64 sites   2.65375959 nats   exact 2.65375959
   128 sites   2.999356635 nats   exact 2.999356635
   The one-particle Bell state gives 0 nats.

块 :math:`A` 的电荷是其中处于 :math:`|1\rangle` 的量子比特的数目。令 :math:`\rho_{A,Q}`
为去掉不同电荷之间的相干项后的块态。以奈特（nats）为单位，Rényi-2 不对称性为

.. math::

   \Delta S^{(2)}_A = \ln\operatorname{tr}\rho_A^2 - \ln\operatorname{tr}\rho_{A,Q}^2 .

对于 :math:`|+\rangle` 态的乘积态，块是纯态，其电荷服从二项分布，因此
:math:`\operatorname{tr}\rho_{A,Q}^2 = \binom{2\ell}{\ell}/4^\ell`，
:math:`\Delta S = 2\ell\ln 2 - \ln\binom{2\ell}{\ell}`，即 ``exact`` 列。

``MPO::prefix_charge_asymmetry`` 一次扫描即给出 128 格点 MPO 的每一个左侧块的结果。
``charge_asymmetry`` 接受一个稠密的子系统。态 :math:`(|01\rangle + |10\rangle)/\sqrt 2`
具有确定的电荷，因此其不对称性为零。
