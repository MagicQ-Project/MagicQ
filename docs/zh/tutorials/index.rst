教程
====

十八课即 ``examples/tutorials`` 中的 C++ 程序。每一页给出程序本身、运行命令、它在 Apple M4
（Apple clang 17，libc++）上打印的输出，以及该输出中应当核对的内容。CTest 运行每一课，其中
若干课在核对的数值出错时会报错退出：

.. code-block:: sh

   ctest --test-dir build -R lesson_ --output-on-failure

精确结果（态矢量、密度矩阵、精确缩并）在所有平台上都能重现到打印的位数。只有两类输出行可能不同：

* ``sample_basis`` 的测量计数使用 ``std::discrete_distribution``，C++ 标准把它的算法留给
  标准库实现，因此 libstdc++ 与 libc++ 由同一种子抽出的样本不同，但同样有效；
* 计时取决于机器。

张量网络各课中的 Pauli 采样估计量直接使用 64 位随机数发生器的原始输出，在任何标准库下抽样都相同。

除回调接口 ``pauli_blocks``\ （见 :doc:`xor_trace` 一课）外，这里用到的每个函数在 Python
中都以同名提供；参见 :doc:`../quickstart`。各课按下列顺序循序渐进。

.. 页面列表来自 examples/CMakeLists.txt 中注册的课程，顺序由 docs/conf.py 中的
   magicq_lesson_order 决定。

.. magicq-lessons::
