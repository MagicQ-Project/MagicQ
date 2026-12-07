Building this documentation
===========================

The site is one Sphinx project with an English tree (``docs/en``), a Chinese tree
(``docs/zh``) and a shared API reference (``docs/api``). The C++ reference comes from
Doxygen XML through Breathe; the Python reference is generated from the installed
``magicq`` package.

Requirements
------------

* Doxygen 1.9.8 or later.
* The packages in ``docs/requirements.txt`` (Sphinx, Breathe, Furo, sphinx-design).
* The ``magicq`` Python package, built from the same checkout. Its wheel contains the type
  stub ``magicq/_core.pyi`` from which the Python reference is written, and the build runs
  the Python examples of the quickstart.

Commands
--------

From the repository root:

.. code-block:: sh

   python -m pip install . -r docs/requirements.txt
   doxygen docs/Doxyfile
   python -m sphinx -W --keep-going -b html docs docs/_build/html

Sphinx does not run Doxygen. ``docs/conf.py`` reads ``docs/_doxygen/xml`` and stops with an
error if it is missing, so run Doxygen first and again after a header changes. Both output
directories, ``docs/_doxygen`` and ``docs/_build``, are ignored by git. Open
``docs/_build/html/index.html`` to read the result.

What the build checks
---------------------

With ``-W`` every warning fails the build. Besides the usual Sphinx checks (broken
references, missing included files, malformed markup) the project extension
``docs/_ext/magicq_docs.py`` warns when:

* a name in ``magicq.__all__``, or a member of an exported class, has no anchor in the
  written ``api/python.html``;
* the stub disagrees with the imported module: a class member missing from the stub, or a
  different number of overloads;
* a language tree does not have exactly one page per lesson registered in
  ``examples/CMakeLists.txt``, or ``magicq_lesson_order`` in ``conf.py`` lists a different
  set;
* a script shown with ``magicq-python-run`` exits with an error.

The anchor check also runs on its own against a finished build, for example as a separate
CI step:

.. code-block:: sh

   python docs/_ext/magicq_docs.py docs/_build/html

It prints the number of verified names and exits with status 1 if any is missing. With
``--require-docstrings``, an exported function, class or member without a docstring is an
error too; ``magicq_python_require_docstrings = True`` in ``conf.py`` does the same inside
the Sphinx build.

How the pages are generated
---------------------------

C++ reference
   One page per public header (``docs/api/cpp``), each a ``doxygenfile`` directive limited
   to public sections.
Python reference
   ``docs/api/python.rst`` shows the package docstring with ``automodule`` and then the
   ``magicq-python-api`` directive, which writes every exported name from the stub:
   overloads, property types, static methods and docstrings. A name the stub does not
   cover falls back to autodoc of the live module (``autoclass``, or ``autofunction`` with
   the signatures nanobind writes into each docstring).
Tutorials
   Each lesson page holds the explanation in its language and a ``magicq-lesson``
   directive, which includes the current ``examples/tutorials/NAME.cpp`` and its run
   command. The tutorial index of each language lists the registered lessons in the order
   of ``magicq_lesson_order``.
Quickstart
   The C++ code is included from the lessons; the Python scripts in ``docs/snippets`` run
   during the build and their output is inserted.

Adding a lesson
---------------

1. Add ``examples/tutorials/NAME.cpp`` and register ``NAME`` in the ``foreach(lesson ...)``
   list of ``examples/CMakeLists.txt``.
2. Add ``NAME`` to ``magicq_lesson_order`` in ``docs/conf.py``.
3. Write ``docs/en/tutorials/NAME.rst`` and ``docs/zh/tutorials/NAME.rst``, each with
   ``.. magicq-lesson:: NAME`` followed by the output and the explanation.

The build fails until all three steps are done.
