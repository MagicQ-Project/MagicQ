加速计算
========

按照 :doc:`install` 安装 Python 包。按 NVIDIA 驱动与 CUDA 工具链
选择一种 CuPy。首次执行 CUDA 时会编译内核，实测性能见 :doc:`benchmarks`。

一次变换扫描噪声
----------------

.. code-block:: python

   import magicq as mq
   import numpy as np

   psi = mq.State.plus(1)
   mq.Circuit(1).t(0).apply(psi)
   curve = mq.noise_scan(psi, np.linspace(0, 1, 101))
   print(curve.backend, curve.witness2[20])

预期得到 cpu 和约 −0.127706。负值只表示见证量无法判定。
这里每个比特在制备完成后独立经历一次同强度退极化。
权重为 w 的泡利系数乘以 (1-p) 的 w 次方。按权重分别累加二次矩和
四次矩后，即可复用一次变换计算整条曲线。门与噪声交替时要逐层演化。

接入已有程序
------------

把 C 连续、对齐的 complex128 态矢或密度矩阵传给 ``mq.measure``。
CPU 上用 ``mq.batch_moments(a, kind="state")`` 计算多行态矢，
用 ``kind="density"`` 计算一批密度矩阵。返回顺序与输入一致。

.. code-block:: python

   import cupy as cp
   from magicq import gpu
   from magicq.gpu_evolution import noisy_layers

   data = cp.asarray(psi.amplitudes())
   print(float(gpu.sre2(data)))
   layers = [mq.Circuit(1).h(0), mq.Circuit(1).t(0)]
   rho = noisy_layers(data, layers, [0.01, 0.05, 0.1])
   print(gpu.moments(rho, kind="density").witness2.get())

默认按输入所在设备执行。指定 ``device="cuda"`` 可以显式上传 CPU 输入。
支持当前设备上的 CuPy、PyTorch CUDA 和 JAX CUDA 数组。用 DLPack
交换数据时，PyTorch 应先 detach，JAX 需开启双精度。保持输入有效且
不被修改，直到对应的计算流完成。输出为 CuPy 数组。需要梯度时请使用下文的 PyTorch 接口。

精确计算量仍随比特数指数增长。CUDA 接口允许 1 到 22 比特，
本轮纯态最大实测为 18 比特。14 比特稠密密度矩阵本身就占 4 GiB。
默认半正定检查耗时随矩阵维数呈三次方增长。只对已验证的输入使用
``validate=False``。默认 256 MiB 的临时空间预算不含输入、输出、
验证、内存池和底层库工作区。

长链可用 ``magicq.gpu_evolution.GpuMPS`` 进行开放边界 XXZ TEBD、
双格点更新与局部约化。小键维时频繁同步可能使 GPU 更慢。
GPU 基态和淬火计算见下文。TeNPy 导入和 CPU 续算见
``magicq.workflows`` 以及仓库内的 ``docs/WORKFLOWS.md``。

选择计算结果
------------

只求单个纯态的二阶稳定子 Rényi 熵时，用 ``gpu.sre2(data)``。
只求归一化四阶矩时，用 ``gpu.fourth_moment(data)``。需要按泡利权重
分组的二阶和四阶矩时，用 ``mq.measure(data)``。当每个格点在末端
经历相同强度的局域退极化时，权重为 :math:`w` 的泡利串的期望值
乘以 :math:`(1-p)^w`，因此整条噪声曲线只需一次变换。

.. code-block:: python

   inputs = cp.stack([data, data.conj()])
   results = gpu.moments(inputs, kind="state")
   print(results.sre2.get())

形状为 ``(B,d,d)`` 的混态批次需指定 ``kind="density"``。不传
``kind`` 时，方阵按单个密度矩阵处理。正的 ``witness2`` 可以
证实量子魔法，非正值无法判断。完整接口见 :doc:`../api/python`。

框架间传递数据
--------------

使用 CuPy 快速路径时，先将 PyTorch 输入分离出自动求导图。非默认流需要让 CuPy 与 PyTorch
使用同一条流。以下示例使用 CuPy 14。

.. code-block:: python

   import torch

   x = torch.as_tensor(psi.amplitudes(), device="cuda").detach()
   with cp.cuda.Stream.from_external(torch.cuda.current_stream()):
       entropy = torch.from_dlpack(mq.measure(x).sre2)
   print(entropy.item())

JAX 要在创建输入前打开双精度。以下操作在 JIT 和求导之外执行。

.. code-block:: python

   import jax

   jax.config.update("jax_enable_x64", True)
   x = jax.device_put(psi.amplitudes(), jax.devices("gpu")[0])
   entropy = jax.dlpack.from_dlpack(mq.measure(x).sre2)
   print(float(entropy))

TensorFlow 需要显式通过 CuPy 交换一次性的 DLPack 胶囊。保留输入直到
计算完成，在返回前同步计算流。建议分开运行三段示例，避免争用显存。

.. code-block:: python

   import tensorflow as tf

   with tf.device("/GPU:0"):
       x = tf.constant(psi.amplitudes())
       view = cp.from_dlpack(tf.experimental.dlpack.to_dlpack(x))
       entropy = mq.measure(view).sre2
       cp.cuda.get_current_stream().synchronize()
       print(tf.experimental.dlpack.from_dlpack(entropy.__dlpack__()).numpy())

开放自旋链
----------

八格点基态能量约为 −3.37493260。改变各向异性后，检查新哈密顿量
的能量漂移。计算中间两个自旋的魔法见证量只需一个四阶约化密度矩阵。

.. code-block:: python

   import magicq as mq
   from magicq import gpu_sweeps as tn

   h = mq.OperatorMPO.xxz(8)
   ground = tn.dmrg(h, mq.MPS.product("01" * 4), sweeps=5, max_bond=16)
   print(ground.sweep_energies[-1], ground.sweep_converged)
   quench = mq.OperatorMPO.xxz(8, delta=0.5)
   run = tn.tdvp(quench, ground.state, dt=0.05, steps=4, max_bond=16)
   print(run.energies, run.discarded_weight_sum)
   print(float(mq.measure(run.state.reduced([3, 4])).witness2))

两次求解默认使用 CUDA。将两处参数均设为 ``backend="numpy"``
可做 CPU 对照。使用 HIP 版 CuPy 时选择 ``backend="rocm"``，
再将末态通过 ``to_cpu()`` 转回 CPU 测量。检查局部残差和截断损失，
并分别增大键维、缩小时间步长以估计数值误差。

无限二维晶格
------------

下面的双格点晶胞是直积态。两格点的相位相反，单点见证量和纯态
稳定子熵都应为 :math:`\log_2(4/3)`。处理纠缠态时应比较多个环境
键维，检查残差及截断位置的奇异值间隙。

.. code-block:: python

   import numpy as np
   from magicq import gpu_ctm, multi_gpu

   v = np.array([1.0, np.exp(0.25j * np.pi)]) / np.sqrt(2)
   site = v.reshape(1, 1, 1, 1, 2)
   cell = mq.UnitCellIPEPS(1, 2, [site, site.conj()])
   env = gpu_ctm.ctmrg(cell, chi=4, iterations=12)
   print(env.converged, env.residual)
   print(float(mq.measure(env.density(0, 0)).witness2))
   print(multi_gpu.moments(v).sre2)

多张 NVIDIA 卡上，最后一行按 XOR 行切分任务，每张卡需要容纳全部输入。
独立样本可用 ``multi_gpu.batch_moments``，独立晶胞可用
``gpu_ctm.batch_ctmrg``，两者均按原顺序返回主机数组。

可微观测量
----------

安装与设备匹配的 PyTorch 后，直接将带梯度的张量传入 ``measure``。
对没有梯度的输入可显式指定 ``device="torch"``。ROCm 版 PyTorch 沿用
``cuda`` 设备名。Apple Metal 使用 float32 或 complex64，并关闭 CPU 回退。

.. code-block:: python

   import torch
   import magicq as mq

   device = "cuda"  # "mps" on Apple Silicon, "cpu" for a reference run
   angle = torch.tensor(0.37, device=device, requires_grad=True)
   state = torch.stack([angle.cos(), angle.sin()])
   entropy = mq.measure(state).sre2
   entropy.backward()
   print(entropy.item(), angle.grad.item())

量子门和噪声通道的参数梯度见 ``magicq.torch``。使用
``magicq.torch_mps.reduced`` 可以对链上局部密度矩阵求导。
CuPy 求解器和多卡归约不记录梯度。

淬火过程的梯度
--------------

先用第一个参数制备基态，再用第二个参数控制淬火后的演化。
第三个参数给出每一步的时长。保留三个参数的张量形式，直到完成双格点测量。

.. code-block:: python

   import magicq as mq
   import torch
   from magicq import torch_sweeps as tn, torch_mps as tm

   p = torch.tensor([0.73, 0.35, 0.05], dtype=torch.float64, requires_grad=True)
   g = tn.dmrg(tn.xxz(8, p[0]), mq.MPS.product("01010101"), sweeps=2, max_bond=8)
   out = tn.tdvp(tn.xxz(8, p[1]), g.state, p[2], steps=2, max_bond=8)
   w = tm.local_witness2(out.state, [3, 4])
   print(w.item(), torch.autograd.grad(w, p)[0].tolist())

三个导数约为 −0.1452、0.0061 和 −0.0496。在参数张量上设置
``device="cuda"`` 可使用 NVIDIA GPU。长链演化可以在 TDVP 中设置
``checkpoint=True`` ，用反向传播时的重计算节省显存。

周期环境的梯度
--------------

周期晶胞最后一个格点的变化通过环境影响第一个格点的密度矩阵。
四个格点按行排列。每个张量的指标依次为上、左、下、右、物理。

.. code-block:: python

   from magicq import torch as mt, torch_ctm

   gen = torch.Generator().manual_seed(823)
   a = torch.randn(4, 2, 2, 2, 2, 2, dtype=torch.complex128, generator=gen)
   a.requires_grad_()
   env = torch_ctm.ctmrg(a, rows=2, cols=2, chi=7, iterations=3)
   w = mt.witness2(env.density(0, 0))
   grad, = torch.autograd.grad(w, a)
   print(grad[3].norm().item(), env.min_relative_gap)

在 CPU 上，对角格点的梯度范数约为 0.181。CTMRG 也可开启
``checkpoint=True`` 以节省显存。两例均使用双精度，支持 CPU 和 CUDA。
ROCm 仍处于实验阶段。这里计算固定扫描次数下的一阶导数，要求截断秩在局部
不变且局部基态孤立。逐步增大键维和扫描次数，检查物理量及其导数是否都趋于稳定。
遇到能级交叉或过小的谱隙时，梯度可能失效。损失应为规范不变的实数。

后端选择
--------

大量小矩阵分解可以先用 CPU。比较同一可观测量时，将实际需要的设备传输也计时。
以 0.5.0 预览版的 48 格点 XX 链淬火为例，Colab 的 Xeon CPU 运行 NumPy
用时 0.420 秒，同一实例的 L4 用时 1.800 秒。两者在同一演化时刻的最大近邻
约化态迹距离均为 :math:`4.46\times 10^{-5}`。

下表取三次预热后正式计算的中位数。前两行在 M4 CPU 上运行，比较时同时约束
局部密度矩阵和能量密度误差。最后一行在同一张 T4 上，使用 PyTorch 计算无限
Ising 晶格近邻关联对耦合强度的一阶导数。双方的关联值与导数均通过精度检查。

.. list-table::
   :header-rows: 1

   * - 计算
     - MagicQ
     - 对照
   * - DMRG，96 格点，键维 48
     - NumPy，9.18 秒
     - quimb，10.26 秒
   * - DMRG，128 格点，键维 64
     - NumPy，33.43 秒
     - quimb，32.20 秒
   * - CTMRG 响应，环境维数 8
     - PyTorch，0.571 秒
     - YASTN，21.11 秒

两组 DMRG 的链长和键维都发生了变化，仅凭这两组数据无法确定性能交叉点。
源码中的 ``benchmarks/ACCURACY.md`` 记录了测量方法与原始数据。
在源码根目录运行 ``python benchmarks/check_accuracy.py`` 可以用 CPU 核验已有记录。

大键维计算
----------

实数初态配合可精确变为实数的 MPO 时，可以关闭初始扰动，使用双精度实数
执行 DMRG。初态可能困在不变子空间时，应保留扰动并更换初态检查结果。

.. code-block:: python

   import magicq as mq
   from magicq import gpu_sweeps as tn

   h = mq.OperatorMPO.xxz(8)
   start = mq.MPS.product("01" * 4)
   ground = tn.dmrg(h, start, max_bond=16, initial_jitter=0, backend="numpy")
   print(ground.sweep_energies[-1], ground.largest_bond)

基态能量应接近 −3.37493260。在 NVIDIA 显卡上可将后端换成 ``"cuda"``。
如需全程使用复数，请设 ``real_if_possible=False``。两种方式的结果均可
直接用于复数时间演化。

存储的最大键维只能给出物理秩的上界。在仓库根目录运行以下命令，
可独立验证 22 格点嵌套配对链的中心秩。

.. code-block:: console

   python benchmarks/bond_dmrg.py --backend cuda --pairs 11 --real --repeat 4 --profile

初态的中心秩为 1024，基态的中心切分有 2048 个非零施密特系数。
仅中心一条键达到这个维度。程序还会重构态矢量，检查最小施密特系数的下界
是否为正，并验证残差是否低于 :math:`10^{-8}`。

安装 quimb 1.16.0 后，可以从直积态开始，在同一块显卡上运行 128 格点 XX 链。

.. code-block:: console

   python benchmarks/accuracy_chain.py --task dmrg --backend cuda --gpu-peer --sites 128 --dmrg 64:6 --dmrg-dtype float64

这里的 ``64:6`` 表示键维上限为 64，执行六轮完整双向扫描。
程序会逐一检查全部 127 条近邻键。相互作用 XXZ 链的对照实验和独立参考解
详见 ``benchmarks/SWEEPS.md``。

对可训练的 PyTorch 格点张量，可以在 ``torch_mps.local_witness2`` 中传入
``checkpoint=True``。反向传播时分段重算环境，以额外的计算时间换取更低的
显存峰值。NVIDIA L4 上的实测结果见 ``benchmarks/BONDS.md``。

在 CUDA 上计算所有子系统
------------------------

对同一输入态扫描多组末端退极化概率时，可以复用支集表。
计算结果保留在当前 GPU 上。最低位表示第 0 个格点。
掩码 5 选择格点 0 和 2，第 0 行对应空子系统。

.. code-block:: python

   import cupy as cp
   import magicq as mq
   from magicq import gpu

   state = mq.State.plus(3)
   mq.Circuit(3).t(0).cnot(0, 2).apply(state)
   data = cp.asarray(state.amplitudes())
   table = gpu.support_moments(data)
   for p in (0., .05, .1):
       result = table.moments([p, 0., p])
       print(float(result.witness2[5]))

CUDA 支集表接受 1 到 20 个量子比特的单个 complex128 态矢量或密度矩阵。
密度矩阵的存储开销仍随量子比特数指数增长。工作区上限包括分组累加与 Walsh 变换的临时存储。
输入、验证、后端归约、输出和 CUDA 内存池须单独计入。
并发加法顺序可能改变末位舍入，判断见证量符号时须设置容差。
使用 CPU 时，``mq.support_moments(state).region(5)`` 可只计算一个掩码的结果。
