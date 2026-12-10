中文文档
========

MagicQ 在 CPU 上计算纯态与混合态的非稳定子性（magic）。全部算法以 C++17 实现；Python
模块调用同一个库，名称与 C++ 相同。少数专用的 C++ 例程没有 Python 绑定，:doc:`../api/python`
列出了它们。

* :doc:`install`：构建 C++ 库、测试与程序，以及 Python 模块。
* :doc:`quickstart`：用 C++ 和 Python 并列完成同样的计算，并说明哪些输入被复制、哪些被借用。
* :doc:`tutorials/index`：逐一讲解 ``examples/tutorials`` 中的十八课 C++ 程序。
* :doc:`physics`：用 ``applications`` 中的程序重现多体研究。
* :doc:`performance`：用 ``benchmarks`` 中的程序重现 CPU 性能测量。
* :doc:`docs`：构建本站，并列出构建时的检查项。
* :doc:`../api/index`：列出全部公开的 C++ 声明与 Python 名称（英文，两种语言共用）。

.. toctree::
   :maxdepth: 2

   install
   quickstart
   tutorials/index
   physics
   performance
   docs
