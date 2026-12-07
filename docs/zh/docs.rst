构建本文档
==========

本站点是一个 Sphinx 项目，包含英文页面树（``docs/en``）、中文页面树（``docs/zh``）和共用的 API 参考（``docs/api``）。C++ 参考由 Doxygen XML 经 Breathe 生成；Python 参考由已安装的 ``magicq`` 包生成。

依赖
----

* Doxygen 1.9.8 或更高版本。
* ``docs/requirements.txt`` 中列出的软件包（Sphinx、Breathe、Furo、sphinx-design）。
* 从同一份检出构建的 ``magicq`` Python 包。它的 wheel 包含类型存根 ``magicq/_core.pyi``，Python 参考即据此写出；构建过程中还会运行快速入门中的 Python 示例。

命令
----

在仓库根目录下执行：

.. code-block:: sh

   python -m pip install . -r docs/requirements.txt
   doxygen docs/Doxyfile
   python -m sphinx -W --keep-going -b html docs docs/_build/html

Sphinx 不会运行 Doxygen。``docs/conf.py`` 读取 ``docs/_doxygen/xml``，若该目录不存在则报错退出，因此请先运行 Doxygen，并在头文件改动后重新运行。两个输出目录 ``docs/_doxygen`` 和 ``docs/_build`` 都被 git 忽略。打开 ``docs/_build/html/index.html`` 即可阅读结果。

构建会检查什么
--------------

使用 ``-W`` 时，任何警告都会使构建失败。除了常规的 Sphinx 检查（失效的引用、缺失的被包含文件、格式错误的标记）之外，项目扩展 ``docs/_ext/magicq_docs.py`` 会在以下情况发出警告：

* ``magicq.__all__`` 中的某个名称或某个导出类的成员，在生成的 ``api/python.html`` 中没有锚点；
* 存根与导入的模块不一致：存根中缺少某个类成员，或重载数目不同；
* 某个语言树并非对 ``examples/CMakeLists.txt`` 中注册的每一课恰好各有一个页面，或 ``conf.py`` 中的 ``magicq_lesson_order`` 列出的集合与之不同；
* 用 ``magicq-python-run`` 展示的脚本以错误退出。

锚点检查也可以针对已完成的构建单独运行，例如作为独立的 CI 步骤：

.. code-block:: sh

   python docs/_ext/magicq_docs.py docs/_build/html

它打印通过验证的名称数目；若有任何名称缺失，则以状态码 1 退出。加上 ``--require-docstrings`` 后，缺少 docstring 的导出函数、类或成员也算作错误；在 ``conf.py`` 中设置 ``magicq_python_require_docstrings = True`` 可在 Sphinx 构建内部实现同样的检查。

页面如何生成
------------

C++ 参考
   每个公开头文件对应一个页面（``docs/api/cpp``），每页是一条仅限于公开部分的 ``doxygenfile`` 指令。
Python 参考
   ``docs/api/python.rst`` 先用 ``automodule`` 显示包的 docstring，然后是 ``magicq-python-api`` 指令，它根据存根写出每个导出名称：重载、属性类型、静态方法和 docstring。存根未覆盖的名称退回到对运行时模块的 autodoc（``autoclass``，或 ``autofunction`` 配合 nanobind 写入每个 docstring 的签名）。
教程
   每个课页面包含用该语言写的讲解和一条 ``magicq-lesson`` 指令，该指令引入当前的 ``examples/tutorials/NAME.cpp`` 及其运行命令。每种语言的教程索引按 ``magicq_lesson_order`` 的顺序列出已注册的课。
快速入门
   C++ 代码引自各课；``docs/snippets`` 中的 Python 脚本在构建时运行，其输出被插入页面。

添加一课
--------

1. 添加 ``examples/tutorials/NAME.cpp``，并在 ``examples/CMakeLists.txt`` 的 ``foreach(lesson ...)`` 列表中注册 ``NAME``。
2. 将 ``NAME`` 加入 ``docs/conf.py`` 中的 ``magicq_lesson_order``。
3. 编写 ``docs/en/tutorials/NAME.rst`` 和 ``docs/zh/tutorials/NAME.rst``，每个文件都包含 ``.. magicq-lesson:: NAME``，其后是输出和讲解。

三个步骤全部完成之前，构建都会失败。
