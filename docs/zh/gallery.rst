研究案例
========

在 Colab 中打开案例，按顺序运行各单元。所有案例都能在 CPU 上完成，
最后一个案例需要 PyTorch。先与图中的结果核对，再改变物理参数。

.. tip::

   **随机线路中的魔性传播**

   从 8 到 1024 个量子比特，逐层查看稳定子 Rényi 熵与 Haar 参考值的差距。

   `查看图 2 的交互复现 <../_static/haar.html?lang=zh>`__ · `在 Colab 运行 <https://colab.research.google.com/github/MagicQ-Project/MagicQ/blob/main/applications/haar.ipynb>`__

.. _zh-noise:

噪声下的魔性
------------

给 T 态加入退极化噪声，比较对数鲁棒性与二阶见证量。当噪声强度介于约 0.157 和 0.293 之间时，见证量不再给出肯定结论，鲁棒性却仍能检出魔性。

.. container:: mq-pair

   `在 Colab 中运行 <https://colab.research.google.com/github/MagicQ-Project/MagicQ/blob/v0.7.0/python/examples/gallery/noise.ipynb>`__ · `查看笔记本 <https://github.com/MagicQ-Project/MagicQ/blob/v0.7.0/python/examples/gallery/noise.ipynb>`__

.. image:: /_static/gallery/noise.png
   :alt: 噪声下的魔性
   :class: mq-gallery
   :width: 100%

.. _zh-mpemba:

魔性姆潘巴效应
--------------

对六个局域自旋取 96 组无序实现并求平均。初始魔性很小的态在演化中超过了起初魔性更大的态。将弛豫曲线与 `原文图 1(c) <https://arxiv.org/abs/2610.08769>`_ 做定性比较。

.. container:: mq-pair

   `在 Colab 中运行 <https://colab.research.google.com/github/MagicQ-Project/MagicQ/blob/v0.7.0/python/examples/gallery/mpemba.ipynb>`__ · `查看笔记本 <https://github.com/MagicQ-Project/MagicQ/blob/v0.7.0/python/examples/gallery/mpemba.ipynb>`__

.. image:: /_static/gallery/mpemba.png
   :alt: 魔性姆潘巴效应
   :class: mq-gallery
   :width: 100%

.. _zh-criticality:

有限伊辛链
----------

研究 6、8、10 个自旋的开放边界伊辛链。先用自由费米子解核对 DMRG 能量，再观察稳定子 Rényi 熵密度峰值随链长的变化。

.. container:: mq-pair

   `在 Colab 中运行 <https://colab.research.google.com/github/MagicQ-Project/MagicQ/blob/v0.7.0/python/examples/gallery/criticality.ipynb>`__ · `查看笔记本 <https://github.com/MagicQ-Project/MagicQ/blob/v0.7.0/python/examples/gallery/criticality.ipynb>`__

.. image:: /_static/gallery/criticality.png
   :alt: 有限伊辛链
   :class: mq-gallery
   :width: 100%

.. _zh-spreading:

魔性传播
--------

旋转 XX 链的中心自旋，跟踪单格点鲁棒性的时空变化。用真空和单激发子空间内的精确解检验 TEBD 和 TDVP。

.. container:: mq-pair

   `在 Colab 中运行 <https://colab.research.google.com/github/MagicQ-Project/MagicQ/blob/v0.7.0/python/examples/gallery/spreading.ipynb>`__ · `查看笔记本 <https://github.com/MagicQ-Project/MagicQ/blob/v0.7.0/python/examples/gallery/spreading.ipynb>`__

.. image:: /_static/gallery/spreading.png
   :alt: 魔性传播
   :class: mq-gallery
   :width: 100%

.. _zh-gradients:

可微分量子线路
--------------

使用 PyTorch 通过受控门对稳定子 Rényi 熵求导，优化旋转角度。将求得的最佳角度与完整扫描比较。

.. container:: mq-pair

   `在 Colab 中运行 <https://colab.research.google.com/github/MagicQ-Project/MagicQ/blob/v0.7.0/python/examples/gallery/gradients.ipynb>`__ · `查看笔记本 <https://github.com/MagicQ-Project/MagicQ/blob/v0.7.0/python/examples/gallery/gradients.ipynb>`__

.. image:: /_static/gallery/gradients.png
   :alt: 可微分量子线路
   :class: mq-gallery
   :width: 100%
