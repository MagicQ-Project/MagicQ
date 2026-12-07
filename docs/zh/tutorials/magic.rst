稳定子 Rényi 熵
========================

定义见 Leone、Oliviero 和 Hamma，Phys. Rev. Lett. 128, 050402 (2022)，doi:10.1103/PhysRevLett.128.050402。

.. magicq-lesson:: magic

.. code-block:: text
   :caption: 输出（精确）

   T|+>: <I> <X> <Y> <Z> = 1 0.707107 0.707107 0
   |0>: M2 = 0  (enumeration 0)
   |+>: M2 = 6.40685e-16  (enumeration 6.40685e-16)
   Bell: M2 = -6.40685e-16  (enumeration -6.40685e-16)
   T|+>: M2 = 0.415037  (enumeration 0.415037)
   T|+> T|+>: M2 = 0.830075  (enumeration 0.830075)
   Clifford on T|+> T|+>: M2 = 0.830075  (enumeration 0.830075)
   T|+>: M1 M2 M3 = 0.5 0.415037 0.339036

稳定子态满足 :math:`M_2 = 0`。:math:`|+\rangle` 和 Bell 对给出的
:math:`\pm 6.4\times10^{-16}` 是舍入误差；MagicQ 原样返回计算值，不做裁剪。:math:`M_2`
对乘积态具有可加性（两份副本给出 0.415037 的两倍），并且在 Clifford 线路下保持不变（一个
CNOT 和一个 Hadamard 门之后仍为 0.830075）。

``moments`` 使用快速 Pauli 变换；``reference_moments`` 枚举全部 :math:`4^N` 个 Pauli
串，作为独立的核验。两者在打印出的每一位数字上都一致。

``renyi_entropies(psi, orders)`` 计算

.. math::

   M_\alpha = \frac{1}{1-\alpha}\log_2 \sum_P \Xi_P^\alpha - N, \qquad
   \Xi_P = \frac{\langle P\rangle^2}{2^N},

并在 :math:`\alpha = 1` 处取 Shannon 极限。对 :math:`T|+\rangle`，:math:`\Xi = (1/2, 1/4, 1/4, 0)`
给出 :math:`M_1 = 1/2`、:math:`M_2 = \log_2(4/3)` 和 :math:`M_3 = 0.339036`；熵随阶数增大而减小。
