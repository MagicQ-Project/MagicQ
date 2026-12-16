Python 自旋链计算
=================

运行 ``python -m pip install magicq`` 即可在 CPU 上开始计算。以下示例需要
0.7.0 或更新版本。用 DMRG 求解八个自旋的基态，再测量中间切口的纠缠和
中央两格点的量子魔性见证量。

.. code-block:: python

   import magicq as mq

   h = mq.models.xxz(8, delta=1.0)
   run = mq.dmrg(h, chi=16, device="auto")
   print(run.device, round(run.energy, 6))
   print(round(run.entanglement(), 6), round(run.magic(), 6))

预期输出为 ``cpu -3.374933`` 和 ``0.659277 -2.336517``。
第一行的数值是总能量。开边界 XXZ 链默认交换强度为 :math:`J=1`，
自旋算符为 :math:`S^a=\sigma^a/2`。

.. math::

   H=J\sum_j(S_j^x S_{j+1}^x+S_j^y S_{j+1}^y+\Delta S_j^z S_{j+1}^z).

横场 Ising 链可用 ``mq.models.ising(8, field=1.0)`` 构造。
该模型直接使用泡利矩阵，各项为 :math:`-J X_j X_{j+1}` 和 :math:`-h Z_j`。

解读结果
--------

* ``run.entanglement(4)`` 是格点 0 到 3 的冯诺依曼熵，以比特计。
  例子中的正值说明这个切口两侧存在纠缠。
* ``run.magic([3, 4])`` 给出中央两个格点的混态见证量 :math:`W_2`。
  超过数值误差的正值可以确认魔性的存在。这里得到负值，无法据此下结论。
  在 CPU 上可用 ``run.state.sample_sre2(2000, 19)`` 估计整条链的二阶稳定子
  Rényi 熵，并检查 ``lower_95`` 和 ``upper_95`` 给出的区间。
* 奇数长度时，默认在前 :math:`\lfloor N/2\rfloor` 个格点之后切开。
  默认见证量取切口两侧紧邻的格点。使用这些方法时，请保持返回的态不变。

收敛检查
--------

默认从交替排列的乘积态开始，最多执行六次完整的往返扫描。
``chi`` 限制保留的 Schmidt 值个数。长链计算应分别改变键维上限、截断阈值和初态。

.. code-block:: python

   for cap in (4, 8, 16):
       result = mq.dmrg(h, chi=cap, sweeps=8, cutoff=1e-12)
       stats = result.raw
       print(cap, result.energy, stats.sweep_converged,
             stats.last_discarded_weight_sum, stats.max_local_residual)

舍弃权重描述局部截断，不能直接给出总能量或见证量的严格误差上界。
应检查目标物理量本身是否稳定。若要指定初始 MPS，请显式给出 ``chi``。
原来的 ``mq.dmrg(h, initial, options)`` 仍返回原生 ``GroundState``，
可精细设置 Krylov 迭代和重启次数。

设备选择
--------

``mq.diagnostics()`` 显示软件版本和可见的加速设备。CPU 计算无需安装可选依赖。
自动模式跟随模型，原生算符使用 C++ CPU 求解器，PyTorch 算符保留在张量所在设备。
用 ``device="cuda"`` 启用 CuPy，用 ``"rocm"`` 试用 HIP CuPy，
或用 ``"numpy"`` 在 CPU 上核对数组求解器。指定的 GPU 不可用时程序会报错。
在 ROCm 上，见证量计算将一个或两个自旋的约化密度矩阵传回 CPU。

要对各向异性参数求导，请安装 PyTorch 并传入标量张量。

.. code-block:: python

   import torch

   delta = torch.tensor(0.75, dtype=torch.float64, requires_grad=True)
   run = mq.dmrg(mq.models.xxz(6, delta), chi=8, sweeps=3)
   print(torch.autograd.grad(run.magic(), delta)[0])

PyTorch 路径执行固定次数的扫描。可查看 ``run.raw.discarded_weight_sum``
了解所有扫描累计的舍弃权重。对有限次求解过程求导需要局部基态非简并且截断秩稳定。
详见 :doc:`accelerated`。
