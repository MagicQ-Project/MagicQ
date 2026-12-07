"""Sphinx extension for the MagicQ documentation.

Python reference
    ``.. magicq-python-api::`` renders every name in ``magicq.__all__`` from the type stub
    ``magicq/_core.pyi`` that nanobind generates from the compiled module and installs with
    the wheel. The stub is the single source of signatures, overloads, property types and
    docstrings. The directive cross-checks the stub against the imported module, and after
    an HTML build every exported name and class member must own an anchor in the written
    page. Any gap is a Sphinx warning, so ``sphinx -W`` fails on it.

Tutorials
    ``.. magicq-lesson:: NAME`` inserts the live source of ``examples/tutorials/NAME.cpp``
    and its run command. ``.. magicq-lessons::`` builds the toctree of one language from
    the lessons registered in ``examples/CMakeLists.txt``. Each language tree must contain
    exactly one page per registered lesson.

Runnable Python snippets
    ``.. magicq-python-run:: /snippets/NAME.py`` shows a script and the output it prints when
    the documentation is built, with the same interpreter and installed magicq. A script
    that fails is a warning.

Standalone HTML check, for example in CI after the Sphinx build:

    python docs/_ext/magicq_docs.py docs/_build/html

With ``--require-docstrings`` (or ``magicq_python_require_docstrings = True`` in conf.py)
an exported function, class or member without a docstring is also an error.
"""

from __future__ import annotations

import ast
import importlib
import importlib.util
import inspect
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
PACKAGE = "magicq"
API_DOCNAME = "api/python"
LANGUAGES = ("en", "zh")

# ---------------------------------------------------------------------------------------
# Python reference from the installed stub
# ---------------------------------------------------------------------------------------

# Dunders that carry no API information of their own. __init__ becomes the class signature.
_HIDDEN_DUNDERS = {"__init__", "__repr__", "__copy__", "__deepcopy__"}


@dataclass
class Routine:
    name: str
    kind: str  # function, method, staticmethod
    signatures: list[str] = field(default_factory=list)
    docs: list[str] = field(default_factory=list)


@dataclass
class Property:
    name: str
    type: str
    doc: str
    writable: bool = False


@dataclass
class Klass:
    name: str
    bases: list[str]
    doc: str
    exception: bool
    init: Routine | None = None
    members: dict[str, Routine | Property] = field(default_factory=dict)


@dataclass
class Stub:
    path: Path
    doc: str
    classes: dict[str, Klass]
    functions: dict[str, Routine]


def stub_path() -> Path:
    spec = importlib.util.find_spec(f"{PACKAGE}._core")
    if spec is None or spec.origin is None:
        raise RuntimeError(f"{PACKAGE}._core is not importable; install the magicq wheel first")
    return Path(spec.origin).with_name("_core.pyi")


def _array_note(call: ast.Call) -> str:
    """nanobind's ndarray constraints, e.g. dict(shape=(None,), order='C', device='cpu',
    writable=False), as a short phrase. Sphinx drops the parentheses of the shape tuple
    when it renders the dict literally, which would print shape=None, None."""
    words = []
    for keyword in call.keywords:
        try:
            value = ast.literal_eval(keyword.value)
        except ValueError:
            words.append(ast.unparse(keyword))
            continue
        if keyword.arg == "shape" and isinstance(value, tuple):
            if all(v is None for v in value):
                words.append(f"{len(value)}-D")
            else:
                words.append("shape (" + ", ".join("*" if v is None else str(v) for v in value) + ")")
        elif keyword.arg == "order" and value in ("C", "F"):
            words.append("C-contiguous" if value == "C" else "Fortran-contiguous")
        elif keyword.arg == "device" and value == "cpu":
            continue
        elif keyword.arg == "writable":
            words.append("writable" if value else "read-only")
        else:
            words.append(f"{keyword.arg}={value!r}")
    return ", ".join(words)


class _Annotations(ast.NodeTransformer):
    def visit_Subscript(self, node: ast.Subscript) -> ast.AST:
        self.generic_visit(node)
        items = node.slice.elts if isinstance(node.slice, ast.Tuple) else []
        if (ast.unparse(node.value) == "Annotated" and len(items) == 2
                and isinstance(items[1], ast.Call) and ast.unparse(items[1].func) == "dict"):
            items[1] = ast.Constant(_array_note(items[1]))
        return node


def _annotation(node: ast.expr) -> str:
    return ast.unparse(_Annotations().visit(node))


def _param(arg: ast.arg, default: ast.expr | None) -> str:
    text = arg.arg
    if arg.annotation is not None:
        text += f": {_annotation(arg.annotation)}"
    if default is not None:
        text += (" = " if arg.annotation is not None else "=") + ast.unparse(default)
    return text


def _signature(name: str, fn: ast.FunctionDef, drop_first: bool) -> str:
    a = fn.args
    positional = [*a.posonlyargs, *a.args]
    defaults = [None] * (len(positional) - len(a.defaults)) + list(a.defaults)
    parts: list[str] = []
    for i, (arg, default) in enumerate(zip(positional, defaults)):
        if not (drop_first and i == 0):
            parts.append(_param(arg, default))
        if a.posonlyargs and i == len(a.posonlyargs) - 1 and parts:
            parts.append("/")
    if a.vararg is not None:
        parts.append("*" + _param(a.vararg, None))
    elif a.kwonlyargs:
        parts.append("*")
    parts += [_param(arg, d) for arg, d in zip(a.kwonlyargs, a.kw_defaults)]
    if a.kwarg is not None:
        parts.append("**" + _param(a.kwarg, None))
    text = f"{name}({', '.join(parts)})"
    if fn.returns is not None:
        text += f" -> {_annotation(fn.returns)}"
    return text


def _decorators(fn: ast.FunctionDef) -> set[str]:
    return {ast.unparse(d) for d in fn.decorator_list}


def _add_routine(table: dict, name: str, kind: str, signature: str, doc: str | None) -> None:
    routine = table.get(name)
    if routine is None:
        routine = table[name] = Routine(name, kind)
    routine.signatures.append(signature)
    if doc and doc not in routine.docs:
        routine.docs.append(doc)


def read_stub(path: Path) -> Stub:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    classes: dict[str, Klass] = {}
    functions: dict[str, Routine] = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            _add_routine(functions, node.name, "function", _signature(node.name, node, False),
                         ast.get_docstring(node))
        elif isinstance(node, ast.ClassDef):
            bases = [ast.unparse(b) for b in node.bases]
            exception = any(b.endswith(("Error", "Exception")) for b in bases)
            klass = Klass(node.name, bases, ast.get_docstring(node) or "", exception)
            for item in node.body:
                if not isinstance(item, ast.FunctionDef):
                    continue
                decorators = _decorators(item)
                doc = ast.get_docstring(item)
                if "property" in decorators:
                    klass.members[item.name] = Property(
                        item.name, _annotation(item.returns) if item.returns else "", doc or "")
                elif any(d.endswith(".setter") for d in decorators):
                    member = klass.members.get(item.name)
                    if isinstance(member, Property):
                        member.writable = True
                elif item.name == "__init__":
                    if klass.init is None:
                        klass.init = Routine(node.name, "class")
                    klass.init.signatures.append(
                        _signature(node.name, item, True).removesuffix(" -> None"))
                    if doc and doc not in klass.init.docs:
                        klass.init.docs.append(doc)
                elif item.name in _HIDDEN_DUNDERS:
                    continue
                elif "staticmethod" in decorators:
                    _add_routine(klass.members, item.name, "staticmethod",
                                 _signature(item.name, item, False), doc)
                else:
                    _add_routine(klass.members, item.name, "method",
                                 _signature(item.name, item, True), doc)
            classes[node.name] = klass
    return Stub(path, ast.get_docstring(tree) or "", classes, functions)


def _escape(text: str) -> str:
    """Plain docstring text as reStructuredText; single backticks stay interpreted text."""
    text = text.replace("\\", "\\\\").replace("*", "\\*").replace("|", "\\|")
    return re.sub(r"(\w)_(?=\W|$)", r"\1\\_", text)


def _indent(text: str, prefix: str) -> list[str]:
    return [prefix + line if line.strip() else "" for line in text.splitlines()]


def _signature_block(directive: str, signatures: list[str], indent: str) -> list[str]:
    head = f"{indent}.. {directive}:: "
    lines = [head + signatures[0]]
    lines += [" " * len(head) + s for s in signatures[1:]]
    return lines


def _routine_rst(routine: Routine, indent: str) -> list[str]:
    directive = {"function": "py:function", "method": "py:method",
                 "staticmethod": "py:staticmethod"}[routine.kind]
    lines = _signature_block(directive, routine.signatures, indent) + [""]
    for doc in routine.docs:
        lines += _indent(_escape(doc), indent + "   ") + [""]
    return lines


def _class_rst(klass: Klass) -> list[str]:
    directive = "py:exception" if klass.exception else "py:class"
    signatures = klass.init.signatures if klass.init else [klass.name]
    lines = _signature_block(directive, signatures, "") + [""]
    if klass.bases:
        refs = ", ".join(f":py:class:`{b}`" for b in klass.bases)
        lines += [f"   Bases: {refs}", ""]
    for doc in [klass.doc, *(klass.init.docs if klass.init else [])]:
        if doc:
            lines += _indent(_escape(doc), "   ") + [""]
    for member in klass.members.values():
        if isinstance(member, Property):
            lines += [f"   .. py:property:: {member.name}"]
            if member.type:
                lines += [f"      :type: {member.type}"]
            lines += [""]
            text = _escape(member.doc) if member.doc else ""
            if member.writable:
                text = (text + " Writable." if text else "Writable.")
            if text:
                lines += _indent(text, "      ") + [""]
        else:
            lines += _routine_rst(member, "   ")
    return lines


def _runtime_members(cls: type) -> set[str]:
    base = BaseException if issubclass(cls, BaseException) else object
    return {n for n in dir(cls) if not n.startswith("_") and not hasattr(base, n)}


def _stub_members(stub: Stub, klass: Klass) -> set[str]:
    """Members a stub class declares or inherits from other classes of the stub."""
    names = set(klass.members)
    for base in klass.bases:
        if base in stub.classes and base != klass.name:
            names |= _stub_members(stub, stub.classes[base])
    return names


def _undocumented(stub: Stub, names: list[str]) -> list[str]:
    """Exported functions and classes, and their members, that have no stub docstring."""
    missing = []
    for name in names:
        if name in stub.functions and not stub.functions[name].docs:
            missing.append(name)
        klass = stub.classes.get(name)
        if klass is None:
            continue
        if not klass.doc and not (klass.init and klass.init.docs):
            missing.append(name)
        for member_name, member in klass.members.items():
            if not (member.doc if isinstance(member, Property) else member.docs):
                missing.append(f"{name}.{member_name}")
    return missing


def _is_native_function(obj: object) -> bool:
    """A nanobind function. nanobind functions fail inspect.isroutine, so autodoc does not
    find them as module members, but an explicit autofunction reads the overload
    signatures that nanobind writes at the top of each docstring."""
    return hasattr(obj, "__nb_signature__") or inspect.isroutine(obj)


def build_reference(warn) -> tuple[str, set[str], list[str]]:
    """Return the reST of the reference, the anchors it must produce, and the exported
    names without a docstring in the stub.

    The package overview comes from ``.. automodule:: magicq`` with ``:no-members:`` on the
    page itself. Names the stub does not resolve are documented by autodoc from the live
    module instead (autoclass, or autofunction with nanobind's own signatures)."""
    package = importlib.import_module(PACKAGE)
    path = stub_path()
    if path.is_file():
        stub = read_stub(path)
    else:
        warn(f"{path} is missing; every name falls back to autodoc of the compiled module")
        stub = Stub(path, "", {}, {})
    exported = list(package.__all__)
    expected = {f"{PACKAGE}.{name}" for name in exported}

    classes: list[list[str]] = []
    functions: list[list[str]] = []
    exceptions: list[list[str]] = []
    data: list[list[str]] = []
    for name in exported:
        obj = getattr(package, name, None)
        if name in stub.classes:
            klass = stub.classes[name]
            (exceptions if klass.exception else classes).append(_class_rst(klass))
            if inspect.isclass(obj):
                missing = sorted(_runtime_members(obj) - _stub_members(stub, klass))
                if missing:
                    warn(f"{PACKAGE}.{name} members missing from {path.name}: {', '.join(missing)}")
            expected |= {f"{PACKAGE}.{name}.{m}" for m in klass.members}
        elif name in stub.functions:
            routine = stub.functions[name]
            functions.append(_routine_rst(routine, ""))
            runtime = getattr(obj, "__nb_signature__", None)
            if runtime is not None and len(runtime) != len(routine.signatures):
                warn(f"{PACKAGE}.{name}: {len(runtime)} overloads at run time, "
                     f"{len(routine.signatures)} in {path.name}; the stub is stale")
        elif inspect.isclass(obj):
            kind = "autoexception" if issubclass(obj, BaseException) else "autoclass"
            (exceptions if kind == "autoexception" else classes).append(
                [f".. {kind}:: {PACKAGE}.{name}", "   :members:", "   :undoc-members:", ""])
        elif _is_native_function(obj):
            functions.append([f".. autofunction:: {PACKAGE}.{name}", ""])
        elif obj is not None and not callable(obj):
            data.append([f".. py:data:: {name}", f"   :type: {type(obj).__name__}",
                         f"   :value: {obj!r}", ""])
        else:
            warn(f"{PACKAGE}.{name} is exported but cannot be documented")

    rst = [f".. py:currentmodule:: {PACKAGE}", ""]
    for title, entries in (("Classes", classes), ("Functions", functions),
                           ("Exceptions", exceptions), ("Data", data)):
        if entries:
            rst += [title, "-" * len(title), ""]
            for entry in entries:
                rst += entry
    return "\n".join(rst), expected, _undocumented(stub, exported)


def html_anchor_gaps(html: str, expected: set[str]) -> list[str]:
    anchors = set(re.findall(r'\bid="([^"]+)"', html))
    return sorted(expected - anchors)


# ---------------------------------------------------------------------------------------
# Tutorials from the lessons registered in examples/CMakeLists.txt
# ---------------------------------------------------------------------------------------


def registered_lessons() -> list[str]:
    text = (ROOT / "examples" / "CMakeLists.txt").read_text(encoding="utf-8")
    match = re.search(r"foreach\s*\(\s*lesson\s+([^)]*)\)", text)
    if match is None:
        raise RuntimeError("examples/CMakeLists.txt has no foreach(lesson ...) list")
    return match.group(1).split()


_LESSON_LINE = {
    "en": "Source ``{src}``, executable ``magicq_lesson_{name}``, CTest test ``lesson_{name}``.",
    "zh": "源文件 ``{src}``，可执行文件 ``magicq_lesson_{name}``，CTest 测试 ``lesson_{name}``。",
}


_OUTPUT_CAPTION = {"en": "Output", "zh": "输出"}


def _language(docname: str) -> str:
    head = docname.split("/", 1)[0]
    return head if head in LANGUAGES else "en"


def setup(app):
    from sphinx.util import logging
    from sphinx.util.docutils import SphinxDirective

    logger = logging.getLogger(__name__)

    class PythonApi(SphinxDirective):
        has_content = False

        def run(self):
            location = self.get_location()

            def warn(message: str) -> None:
                logger.warning(message, location=location, type="magicq", subtype="python")

            try:
                text, expected, undocumented = build_reference(warn)
            except Exception as error:  # import failure or unreadable stub
                warn(f"cannot build the Python reference: {error}")
                return []
            if undocumented and self.config.magicq_python_require_docstrings:
                warn(f"{len(undocumented)} names have no docstring in the bindings: "
                     + ", ".join(undocumented))
            self.env.magicq_python_anchors = expected
            self.env.magicq_python_undocumented = undocumented
            self.env.note_dependency(str(stub_path()))
            return self.parse_text_to_nodes(text, allow_section_headings=True)

    class Lesson(SphinxDirective):
        required_arguments = 1
        has_content = False

        def run(self):
            name = self.arguments[0]
            source = ROOT / "examples" / "tutorials" / f"{name}.cpp"
            if name not in registered_lessons():
                logger.warning(f"lesson {name!r} is not registered in examples/CMakeLists.txt",
                               location=self.get_location(), type="magicq", subtype="lesson")
            if not source.is_file():
                logger.warning(f"{source.relative_to(ROOT)} does not exist",
                               location=self.get_location(), type="magicq", subtype="lesson")
                return []
            if not hasattr(self.env, "magicq_lessons"):
                self.env.magicq_lessons = {}
            self.env.magicq_lessons[self.env.docname] = name
            src = f"examples/tutorials/{name}.cpp"
            text = "\n".join([
                _LESSON_LINE[_language(self.env.docname)].format(src=src, name=name),
                "",
                f".. literalinclude:: /../{src}",
                "   :language: cpp",
                f"   :caption: {src}",
                "",
                ".. code-block:: sh",
                "",
                f"   ./build/magicq_lesson_{name}",
            ])
            return self.parse_text_to_nodes(text)

    class PythonRun(SphinxDirective):
        required_arguments = 1
        has_content = False
        option_spec = {"caption": lambda text: text.strip()}

        def run(self):
            relative, absolute = self.env.relfn2path(self.arguments[0])
            self.env.note_dependency(relative)
            location = self.get_location()
            try:
                done = subprocess.run([sys.executable, "-I", absolute], cwd=ROOT, text=True,
                                      capture_output=True, timeout=600, check=False)
            except (OSError, subprocess.TimeoutExpired) as error:
                logger.warning(f"{self.arguments[0]} did not run: {error}", location=location,
                               type="magicq", subtype="snippet")
                return []
            if done.returncode != 0:
                logger.warning(f"{self.arguments[0]} exited with {done.returncode}:\n{done.stderr}",
                               location=location, type="magicq", subtype="snippet")
                return []
            caption = self.options.get("caption", self.arguments[0].lstrip("/"))
            output = [("   " + line).rstrip() for line in done.stdout.splitlines()]
            text = "\n".join([
                f".. literalinclude:: {self.arguments[0]}",
                "   :language: python",
                f"   :caption: {caption}",
                "",
                ".. code-block:: text",
                f"   :caption: {_OUTPUT_CAPTION[_language(self.env.docname)]}",
                "",
                *output,
            ])
            return self.parse_text_to_nodes(text)

    class Lessons(SphinxDirective):
        has_content = False
        option_spec = {"maxdepth": int}

        def run(self):
            order = list(self.config.magicq_lesson_order)
            registered = registered_lessons()
            for name in sorted(set(order) - set(registered)):
                logger.warning(f"magicq_lesson_order lists {name!r}, which examples/CMakeLists.txt "
                               "does not register", location=self.get_location(),
                               type="magicq", subtype="lesson")
            unordered = sorted(set(registered) - set(order))
            for name in unordered:
                logger.warning(f"registered lesson {name!r} is missing from magicq_lesson_order",
                               location=self.get_location(), type="magicq", subtype="lesson")
            names = [n for n in order if n in registered] + unordered
            depth = self.options.get("maxdepth", 1)
            text = "\n".join([".. toctree::", f"   :maxdepth: {depth}", ""] +
                             [f"   {n}" for n in names])
            return self.parse_text_to_nodes(text)

    def purge(app, env, docname):
        getattr(env, "magicq_lessons", {}).pop(docname, None)

    def merge(app, env, docnames, other):
        if not hasattr(env, "magicq_lessons"):
            env.magicq_lessons = {}
        env.magicq_lessons.update(getattr(other, "magicq_lessons", {}))
        for name in ("magicq_python_anchors", "magicq_python_undocumented"):
            if hasattr(other, name):
                setattr(env, name, getattr(other, name))

    def check_lessons(app, env):
        registered = set(registered_lessons())
        pages = getattr(env, "magicq_lessons", {})
        for language in LANGUAGES:
            prefix = f"{language}/tutorials/"
            found = {doc: n for doc, n in pages.items() if doc.startswith(prefix)}
            for doc, name in sorted(found.items()):
                if doc != prefix + name:
                    logger.warning(f"{doc} shows lesson {name!r}; expected page {prefix}{name}",
                                   type="magicq", subtype="lesson")
            missing = sorted(registered - set(found.values()))
            if missing:
                logger.warning(f"{prefix}: no page for registered lessons {', '.join(missing)}",
                               type="magicq", subtype="lesson")

    def check_html(app, exception):
        if exception is not None or app.builder.format != "html":
            return
        expected = getattr(app.env, "magicq_python_anchors", None)
        if API_DOCNAME not in app.env.all_docs:
            return
        if not expected:
            logger.warning("the Python reference produced no names to check",
                           type="magicq", subtype="python")
            return
        page = Path(app.builder.outdir) / app.builder.get_target_uri(API_DOCNAME)
        if not page.is_file():
            page = Path(app.builder.outdir) / f"{API_DOCNAME}.html"
        gaps = html_anchor_gaps(page.read_text(encoding="utf-8"), expected)
        if gaps:
            logger.warning(f"{page.name} lacks {len(gaps)} documented names: {', '.join(gaps)}",
                           type="magicq", subtype="python")
        else:
            logger.info(f"magicq: {len(expected)} Python names verified in {page.name}")
        undocumented = getattr(app.env, "magicq_python_undocumented", [])
        if undocumented and not app.config.magicq_python_require_docstrings:
            logger.info(f"magicq: {len(undocumented)} Python names have no docstring "
                        "(set magicq_python_require_docstrings = True to make this an error)")

    app.add_config_value("magicq_lesson_order", [], "env", types=[list])
    app.add_config_value("magicq_python_require_docstrings", False, "env", types=[bool])
    app.add_directive("magicq-python-api", PythonApi)
    app.add_directive("magicq-lesson", Lesson)
    app.add_directive("magicq-lessons", Lessons)
    app.add_directive("magicq-python-run", PythonRun)
    app.connect("env-purge-doc", purge)
    app.connect("env-merge-info", merge)
    app.connect("env-check-consistency", check_lessons)
    app.connect("build-finished", check_html)
    return {"version": "1", "parallel_read_safe": True, "parallel_write_safe": True}


def main(argv: list[str]) -> int:
    """Check a finished HTML build against the installed module without Sphinx."""
    strict = "--require-docstrings" in argv[1:]
    args = [a for a in argv[1:] if a != "--require-docstrings"]
    if len(args) != 1:
        print("usage: python docs/_ext/magicq_docs.py [--require-docstrings] HTML_DIR",
              file=sys.stderr)
        return 2
    page = Path(args[0]) / f"{API_DOCNAME}.html"
    problems: list[str] = []
    _, expected, undocumented = build_reference(problems.append)
    gaps = html_anchor_gaps(page.read_text(encoding="utf-8"), expected)
    problems += [f"missing anchor {name}" for name in gaps]
    if undocumented:
        print(f"{len(undocumented)} names without a docstring: {', '.join(undocumented)}",
              file=sys.stderr)
        if strict:
            problems.append("docstrings are required")
    for problem in problems:
        print(problem, file=sys.stderr)
    if not problems:
        print(f"{len(expected)} Python names documented in {page}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
