深入 Pauli 变换
==========================

成对 XOR 块的做法沿用 Huang et al.，Phys. Rev. Research 8, L042005 (2026)，doi:10.1103/f7ss-6tl1。

.. magicq-lesson:: xor_trace

.. code-block:: text
   :caption: 输出（精确）

   D[00] = (0.353553,-0.353553)
   D[10] = (0.000000,0.000000)
   FWHT half = (0.353553,-0.353553)  (0.353553,-0.353553)
   z = 00 01 10 11
   signed: 0.707107 0.707107 0.707107 -0.707107
   F = 0.750000
   M2 = 0.415037 bits

X 掩码 :math:`x` 相同的所有 Pauli 串放在一起处理。它们对各 Z 掩码的 :math:`2^N`
个期望值，可由乘积 :math:`\psi_i \psi^*_{i\oplus x}` 的 Walsh–Hadamard 变换得到。第
:math:`i` 项与第 :math:`i \oplus x` 项互为复共轭，因此只需要其中一半（每对取一个代表）。程序制备
:math:`(|00\rangle + e^{i\pi/4}|11\rangle)/\sqrt 2`，并对 :math:`x = 11` 打印两个代表
:math:`u, v` 及其两点变换 :math:`u \pm v`。该行中每个带符号的期望值都等于
:math:`u \pm v` 的实部或虚部的两倍。

``pauli_blocks(psi, callback)`` 对每个 X 掩码调用一次回调函数，并传入带符号的该行。:math:`x = 11`
对应的行依次为 :math:`XX, YX, XY, YY`\ （Z 掩码决定哪个 X 变成 Y），程序将其与
:math:`(1, 1, 1, -1)/\sqrt 2` 进行比对。四阶矩 :math:`F = 3/4` 和
:math:`M_2 = \log_2(4/3)` 与 :math:`T|+\rangle` 的相同：CNOT 是 Clifford 门。若
:math:`F` 不等于 3/4，程序返回非零退出码。
