研究案例
============

六个案例都可以在 Colab 中用 CPU 运行。先按默认参数运行，再改变噪声、横场或线路深度，观察曲线的变化。最后一个案例使用 PyTorch。

.. _zh-noise:

退极化噪声下的魔性
---------------------------

逐步增加 T 态的退极化噪声，对比精确的对数鲁棒性与二阶魔性见证量。噪声达到 20% 时，见证量已降至零以下，对数鲁棒性仍能检出魔性。

.. container:: mq-pair

   `在 Colab 中运行 <https://colab.research.google.com/github/MagicQ-Project/MagicQ/blob/v0.7.0/python/examples/gallery/noise.ipynb>`__  `查看笔记本 <https://github.com/MagicQ-Project/MagicQ/blob/v0.7.0/python/examples/gallery/noise.ipynb>`__

.. image:: /_static/gallery/noise.svg
   :alt: 退极化噪声下的魔性
   :class: mq-gallery
   :width: 100%

.. _zh-mpemba:

无序自旋链中的魔性姆潘巴效应
------------------------------------------

对六自旋体系的 96 组无序样本取平均，追踪不同初态的魔性变化。改变初态倾角，观察初始魔性较低的态如何在弛豫中反超，并与 `原文 <https://arxiv.org/abs/2610.08769>`__ 的交叉行为做定性比较。

.. container:: mq-pair

   `在 Colab 中运行 <https://colab.research.google.com/github/MagicQ-Project/MagicQ/blob/v0.7.0/python/examples/gallery/mpemba.ipynb>`__  `查看笔记本 <https://github.com/MagicQ-Project/MagicQ/blob/v0.7.0/python/examples/gallery/mpemba.ipynb>`__

.. image:: /_static/gallery/mpemba.svg
   :alt: 无序自旋链中的魔性姆潘巴效应
   :class: mq-gallery
   :width: 100%

.. _zh-criticality:

伊辛临界区的魔性密度峰
---------------------------------

求解含 6、8、10 个自旋的开边界伊辛链，将 DMRG 基态能与自由费米子解析解逐点核对。扫描横场穿过临界区，观察稳定子 Rényi 熵密度峰随链长的变化。

.. container:: mq-pair

   `在 Colab 中运行 <https://colab.research.google.com/github/MagicQ-Project/MagicQ/blob/v0.7.0/python/examples/gallery/criticality.ipynb>`__  `查看笔记本 <https://github.com/MagicQ-Project/MagicQ/blob/v0.7.0/python/examples/gallery/criticality.ipynb>`__

.. image:: /_static/gallery/criticality.svg
   :alt: 伊辛临界区的魔性密度峰
   :class: mq-gallery
   :width: 100%

.. _zh-spreading:

XX 链中的局域魔性传播
------------------------------

对 XX 链的中心自旋施加局域旋转，观察单格点魔性鲁棒性向两侧传播的光锥结构。用真空和单激发子空间中的精确解核对 TEBD 与 TDVP 的演化轨迹。

.. container:: mq-pair

   `在 Colab 中运行 <https://colab.research.google.com/github/MagicQ-Project/MagicQ/blob/v0.7.0/python/examples/gallery/spreading.ipynb>`__  `查看笔记本 <https://github.com/MagicQ-Project/MagicQ/blob/v0.7.0/python/examples/gallery/spreading.ipynb>`__

.. image:: /_static/gallery/spreading.svg
   :alt: XX 链中的局域魔性传播
   :class: mq-gallery
   :width: 100%

.. _zh-haar:

随机量子线路中的魔性传播
------------------------------------

从全零态出发，逐层对相邻比特施加 Haar 随机双比特门，跟踪二阶稳定子 Rényi 熵如何趋近 Haar 参考值。将差距除以比特数后，不同长链的曲线近乎重合，呈指数衰减。张量网络计算覆盖至 1024 个量子比特。

.. container:: mq-pair

   `在 Colab 中运行 <https://colab.research.google.com/github/MagicQ-Project/MagicQ/blob/main/applications/haar.ipynb>`__  `查看笔记本 <https://github.com/MagicQ-Project/MagicQ/blob/main/applications/haar.ipynb>`__  `计算方法 <https://github.com/MagicQ-Project/MagicQ/blob/main/applications/haar.md>`__  `原文 <https://doi.org/10.1038/s41467-025-57704-x>`__

.. raw:: html
   :file: ../_templates/haar.html

.. _zh-gradients:

量子线路的魔性优化
---------------------------

用 PyTorch 求稳定子 Rényi 熵对旋转角的梯度，沿梯度上升方向搜索最优角度。将收敛结果与密集的角度扫描对比，检验极值的位置。

.. container:: mq-pair

   `在 Colab 中运行 <https://colab.research.google.com/github/MagicQ-Project/MagicQ/blob/v0.7.0/python/examples/gallery/gradients.ipynb>`__  `查看笔记本 <https://github.com/MagicQ-Project/MagicQ/blob/v0.7.0/python/examples/gallery/gradients.ipynb>`__

.. image:: /_static/gallery/gradients.svg
   :alt: 量子线路的魔性优化
   :class: mq-gallery
   :width: 100%
