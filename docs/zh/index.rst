中文文档
========

MagicQ 可以计算纯态和混态的量子魔性（非稳定子性）。Python 包内置
C++17 CPU 内核，部分计算支持 CUDA 加速或自动微分。可以从一个含噪量子比特
开始，也可以直接求自旋链基态。

.. code-block:: bash

   python -m pip install magicq==0.7.0

如需计算子系统矩或区间投影，请 :ref:`从源码安装 0.8.0 <zh-source>`。

.. grid:: 1 1 2 2
   :gutter: 2

   .. grid-item-card:: 第一次计算
      :link: quickstart
      :link-type: doc

      比较含噪 T 态的魔性见证量与精确鲁棒性。

   .. grid-item-card:: 研究案例
      :link: gallery
      :link-type: doc

      在 Colab 直接运行七个物理案例，普通 CPU 即可。

   .. grid-item-card:: 自旋链
      :link: frontend
      :link-type: doc

      求基态能量、纠缠熵与局域魔性见证量。

   .. grid-item-card:: 硬件选择
      :link: benchmarks
      :link-type: doc

      比较数值误差、计算用时和内存开销。

中英文文档共用同一份 API 参考。 :doc:`Python <../api/python>` · :doc:`C++ <../api/cpp/index>`

.. toctree::
   :maxdepth: 1

   install
   quickstart
   frontend
   gallery
   tutorials/index
   accelerated
   benchmarks
   physics
   performance
   publications
   docs
