"""Sphinx directives that document a benchopt benchmark from its code.

Nothing here is specific to TSRadar: the directives only rely on the layout
of a benchopt benchmark (``objective.py``, ``datasets/``, ``solvers/``).

- ``.. benchopt-interface::`` renders the data flow between the dataset, the
  objective and the solvers, from the signatures and docstrings of
  ``Objective.set_data``, ``Objective.get_objective`` and
  ``Objective.evaluate_result``.
- ``.. benchopt-components:: datasets`` (or ``solvers``) renders a section
  per component with its parameters and requirements. Each parameter shows
  its type and description from the ``Parameters`` section of the class
  docstring, or of a base class in the benchmark, then its grid of values.
  The build warns on grid parameters without a description, and on
  described parameters that are not in the grid. ``:attrs:`` adds
  class attributes, e.g. ``:attrs: task``. ``:methods:`` lists which of
  the given methods the component defines. ``:group-by:`` groups the
  components by a class attribute, or by their last base class with
  ``:group-by: base``. Instead, the directive content can list sections as
  ``Title: expression`` lines. An expression combines terms with ``and``,
  ``or``, ``not`` and parentheses. A term is ``base:<class>`` (a direct base
  class), ``tag:<tag>`` (in the ``tags`` attribute, shown as badges) or
  ``<attr>:<value>``. Sections keep the order of the lines. A component goes to the most
  specific section it matches: the one whose matches are a subset of the
  others'. Between sections that are not nested, one with a ``tag:`` term
  wins, as tags are set by hand. Components that match nothing go to a last
  "Other" section.
- ``.. benchopt-registry:: package.module.DICT`` renders a dict of functions,
  such as a metrics registry. ``:flag:`` names a set of keys to mark with
  the text of ``:flag-label:``.

The first two directives parse the source files instead of importing them,
so the documentation builds without the dependencies of every component.

The benchmark is the parent folder of ``conf.py``. Set
``benchopt_source_url`` in ``conf.py`` to link each component to its source,
e.g. ``"https://github.com/org/bench/blob/main/{path}"``. Set
``benchopt_group_titles`` to a dict from group keys to section titles. Its
order is the order of the sections, and other groups come after it.
"""

import ast
import importlib
import inspect
import re
from pathlib import Path

from benchopt.benchmark import Benchmark
from benchopt.utils.dynamic_modules import skip_import_ctx
from docutils import nodes
from docutils.parsers.rst import directives
from docutils.statemachine import StringList
from sphinx.ext.napoleon import Config as NapoleonConfig
from sphinx.ext.napoleon.docstring import NumpyDocstring
from sphinx.util import logging
from sphinx.util.docutils import SphinxDirective

logger = logging.getLogger(__name__)


# --- helpers --------------------------------------------------------------


def _source_link(env, path, label):
    url = env.config.benchopt_source_url
    rel = path.relative_to(Path(env.app.confdir).parent).as_posix()
    if not url:
        return f"``{label}``"
    return f"`{label} <{url.format(path=rel)}>`__"


def _find_class(module_file, name):
    tree = ast.parse(module_file.read_text())
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == name:
            return node
    return None


def _arg_names(func):
    args = func.args
    names = [a.arg for a in args.posonlyargs + args.args + args.kwonlyargs]
    names = [n for n in names if n != "self"]
    if args.vararg:
        names.append(f"*{args.vararg.arg}")
    if args.kwarg:
        names.append(f"**{args.kwarg.arg}")
    return names


def _returned_keys(func):
    """Keys of the dict returned by ``func``, when it is a literal."""
    keys = []
    for node in ast.walk(func):
        if not isinstance(node, ast.Return) or node.value is None:
            continue
        value = node.value
        if isinstance(value, ast.Call) and getattr(value.func, "id", "") == "dict":
            for kw in value.keywords:
                keys.append(kw.arg if kw.arg else f"**{ast.unparse(kw.value)}")
        elif isinstance(value, ast.Dict):
            for k, v in zip(value.keys, value.values):
                if k is None:
                    keys.append(f"**{ast.unparse(v)}")
                elif isinstance(k, ast.Constant):
                    keys.append(str(k.value))
    return list(dict.fromkeys(keys))


def _summary(doc):
    """First paragraph of a docstring, on one line."""
    doc = inspect.cleandoc(doc or "")
    return " ".join(doc.split("\n\n")[0].split()) if doc else ""


class _RstDirective(SphinxDirective):
    """Directive that builds reST lines and parses them in place."""

    def rst_lines(self):
        raise NotImplementedError

    def run(self):
        node = nodes.section()
        node.document = self.state.document
        content = StringList(self.rst_lines(), source=self.get_source_info()[0])
        self.state.nested_parse(content, self.content_offset, node, match_titles=True)
        return node.children


# --- benchopt-interface ---------------------------------------------------


class InterfaceDirective(_RstDirective):
    """Data flow between Dataset, Objective and Solver."""

    def rst_lines(self):
        objective_file = Path(self.env.app.confdir).parent / "objective.py"
        self.env.note_dependency(str(objective_file))
        cls = _find_class(objective_file, "Objective")
        if cls is None:
            raise self.error(f"No Objective class in {objective_file}")
        methods = {
            node.name: node
            for node in cls.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        napoleon = NapoleonConfig(napoleon_use_param=True, napoleon_use_rtype=True)

        steps = [
            (
                "Dataset → Objective",
                "``Dataset.get_data()`` returns a dict whose keys are the "
                "arguments of ``Objective.set_data``",
                "set_data",
                _arg_names,
            ),
            (
                "Objective → Solver",
                "``Objective.get_objective()`` returns a dict whose keys are "
                "the arguments of ``Solver.set_objective``",
                "get_objective",
                _returned_keys,
            ),
            (
                "Solver → Objective",
                "``Solver.get_result()`` returns a dict whose keys are the "
                "arguments of ``Objective.evaluate_result``",
                "evaluate_result",
                _arg_names,
            ),
        ]
        lines = []
        for title, intro, method, get_keys in steps:
            lines += [title, "~" * len(title), ""]
            func = methods.get(method)
            if func is None:
                lines += [f"*The objective does not define* ``{method}``.", ""]
                continue
            keys = ", ".join(f"``{k}``" for k in get_keys(func))
            doc = str(NumpyDocstring(ast.get_docstring(func) or "", napoleon))
            # The Python domain groups :param: fields into one readable list.
            lines += [
                f"{intro}: {keys}.",
                "",
                f".. py:method:: Objective.{method}({', '.join(_arg_names(func))})",
                "   :no-index:",
                "",
                *(f"   {line}" for line in doc.splitlines()),
                "",
            ]
        return lines


# --- benchopt-components --------------------------------------------------


def _literal_attrs(cls_node):
    values = {"base": [ast.unparse(b) for b in cls_node.bases]}
    for node in cls_node.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    try:
                        values[target.id] = ast.literal_eval(node.value)
                    except (ValueError, TypeError):
                        values[target.id] = ast.unparse(node.value)
    return values


def _static_attr(comp, name):
    """The attribute, or a note when it is not a literal in the source."""
    try:
        return getattr(comp, name)
    except AttributeError:
        return "*computed at import*"


_TERM = re.compile(r"(\w+):([\w.-]+)")


def _matches(expr, values):
    """Evaluate a section expression such as ``base:X and not tag:Y``."""
    terms = []

    def placeholder(match):
        terms.append(match.groups())
        return f"_{len(terms) - 1}"

    def term(key, value):
        actual = values.get("tags" if key == "tag" else key)
        return value in actual if isinstance(actual, list) else value == actual

    def evaluate(node):
        if isinstance(node, ast.BoolOp):
            results = [evaluate(v) for v in node.values]
            return all(results) if isinstance(node.op, ast.And) else any(results)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return not evaluate(node.operand)
        if isinstance(node, ast.Name) and node.id.startswith("_"):
            return term(*terms[int(node.id[1:])])
        raise ValueError(f"Invalid section expression: {expr!r}")

    tree = ast.parse(_TERM.sub(placeholder, expr.strip()), mode="eval")
    return evaluate(tree.body)


_SECTION = re.compile(r"^(\w[\w ]*)\n-{3,}$", re.M)


def _param_docs(doc):
    """``{name: (type, description)}`` from a numpydoc Parameters section."""
    doc = inspect.cleandoc(doc or "")
    headers = list(_SECTION.finditer(doc))
    for header, nxt in zip(headers, headers[1:] + [None]):
        if header.group(1) == "Parameters":
            body = doc[header.end() : nxt.start() if nxt else len(doc)]
            break
    else:
        return {}
    params, name = {}, None
    for line in body.splitlines():
        if line and not line[0].isspace():
            name, _, kind = line.partition(":")
            for n in name.split(","):
                params[n.strip()] = (kind.strip(), [])
            name = name.split(",")[0].strip()
        elif name and line.strip():
            params[name][1].append(line.strip())
    return {n: (kind, " ".join(desc)) for n, (kind, desc) in params.items()}


def _inherited_param_docs(path, cls_node, root):
    """Parameter docs of the class, then of its bases defined in ``root``."""
    docs = _param_docs(ast.get_docstring(cls_node))
    tree = ast.parse(path.read_text())
    imports = {
        alias.asname or alias.name: node.module
        for node in tree.body
        if isinstance(node, ast.ImportFrom) and node.module
        for alias in node.names
    }
    for base in cls_node.bases:
        name = ast.unparse(base)
        module = imports.get(name)
        if module is None:
            base_path, base_node = path, _find_class(path, name)
        else:
            base_path = root / Path(*module.split("."))
            base_path = (
                base_path / "__init__.py"
                if base_path.is_dir()
                else base_path.with_suffix(".py")
            )
            base_node = _find_class(base_path, name) if base_path.exists() else None
        if base_node is not None:
            inherited = _inherited_param_docs(base_path, base_node, root)
            docs = {**inherited, **docs}
    return docs


def _names(option):
    return [n.strip() for n in (option or "").split(",") if n.strip()]


class ComponentsDirective(_RstDirective):
    """One section per dataset or solver of the benchmark."""

    required_arguments = 1
    has_content = True
    option_spec = {
        "attrs": directives.unchanged,
        "methods": directives.unchanged,
        "group-by": directives.unchanged,
    }

    def component_lines(self, comp, path, cls_node, values):
        methods = _names(self.options.get("methods"))
        defined = {n.name for n in cls_node.body if isinstance(n, ast.FunctionDef)}
        doc = ast.get_docstring(cls_node)
        lines = [comp.name, "~" * len(comp.name), ""]
        if tags := values.get("tags"):
            lines += [" ".join(f":bdg-primary:`{t}`" for t in tags), ""]
        if doc:
            lines += [_summary(doc), ""]
        lines += [f"- **Source**: {_source_link(self.env, path, path.name)}"]
        lines += [
            f"- **{a}**: ``{values[a]}``"
            for a in _names(self.options.get("attrs"))
            if a in values
        ]
        if implemented := [m for m in methods if m in defined]:
            lines += ["- **Implements**: " + ", ".join(f"``{m}``" for m in implemented)]
        params = _static_attr(comp, "parameters")
        if isinstance(params, dict):
            root = Path(self.env.app.confdir).parent
            docs = _inherited_param_docs(path, cls_node, root)
            location = f"{path}:{cls_node.lineno}"
            lines += ["- **Parameters**:", ""]
            for name, grid in params.items():
                kind, desc = docs.get(name, ("", ""))
                if name not in docs:
                    logger.warning(
                        f"{comp.name}: parameter {name!r} is not described "
                        "in the Parameters section of its docstring.",
                        location=location,
                    )
                item = f"  - ``{name}``" + (f" (*{kind}*)" if kind else "")
                item += f": {desc}" if desc else ""
                lines += [item, "", f"    Grid: ``{grid!r}``", ""]
            lines += [""]
            own = _param_docs(doc)
            for name in own.keys() - params.keys():
                logger.warning(
                    f"{comp.name}: parameter {name!r} is described but not "
                    "in the parameter grid.",
                    location=location,
                )
        else:
            lines += [f"- **Parameters**: {params}"]
        reqs = _static_attr(comp, "requirements")
        if isinstance(reqs, list):
            reqs = ", ".join(f"``{r}``" for r in reqs) or "none"
        return lines + [f"- **Requirements**: {reqs}", ""]

    def rst_lines(self):
        kind = self.arguments[0]
        if kind not in ("datasets", "solvers"):
            raise self.error("Argument must be 'datasets' or 'solvers'.")
        cls_name = "Dataset" if kind == "datasets" else "Solver"
        group_by = self.options.get("group-by")

        # Read from the source files, without the components' dependencies.
        with skip_import_ctx():
            benchmark = Benchmark(Path(self.env.app.confdir).parent)
            components = getattr(benchmark, f"get_{kind}")()
        entries = []
        for comp in sorted(components, key=lambda c: c.name.lower()):
            path = Path(comp._module_filename)
            self.env.note_dependency(str(path))
            cls_node = _find_class(path, cls_name)
            values = _literal_attrs(cls_node)
            entries.append((values, self.component_lines(comp, path, cls_node, values)))

        if self.content:
            sections = [line.split(":", 1) for line in self.content if line.strip()]
            matched = {
                title.strip(): {i for i, (v, _) in enumerate(entries) if _matches(e, v)}
                for title, e in sections
            }
            expressions = {title.strip(): e for title, e in sections}
            groups = {title: [] for title in matched}
            groups[f"Other {kind}"] = []
            for i, (_, lines) in enumerate(entries):
                candidates = [t for t, members in matched.items() if i in members]
                # The most specific sections: no other match is a strict subset.
                specific = [
                    t
                    for t in candidates
                    if not any(matched[u] < matched[t] for u in candidates)
                ]
                # Then the ones with a tag, which is set by hand.
                tagged = [t for t in specific if "tag:" in expressions[t]]
                specific = tagged or specific
                if len(specific) > 1:
                    logger.warning(
                        f"{lines[0]} matches sections {specific}, none is a subset "
                        f"of the other: it goes to {specific[0]!r}.",
                        location=self.get_location(),
                    )
                groups[specific[0] if specific else f"Other {kind}"].append(lines)
        elif group_by:
            titles = self.env.config.benchopt_group_titles or {}
            keyed = {}
            for values, lines in entries:
                key = values.get(group_by)
                if group_by == "base":
                    key = key[-1] if key else None
                keyed.setdefault(key, []).append(lines)
            order = list(titles)
            keys = sorted(
                keyed,
                key=lambda k: (order.index(k) if k in order else len(order), str(k)),
            )
            groups = {
                f"No ``{group_by}``"
                if k is None
                else titles.get(k, str(k).replace("_", " ").capitalize()): keyed[k]
                for k in keys
            }
        else:
            return [line for _, lines in entries for line in lines]

        out = []
        for title, members in groups.items():
            if members:
                out += [title, "-" * len(title), ""]
                out += [line for lines in members for line in lines]
        return out


# --- benchopt-registry ----------------------------------------------------


def _import_object(dotted):
    module, _, name = dotted.rpartition(".")
    return getattr(importlib.import_module(module), name)


class RegistryDirective(_RstDirective):
    """List of a dict mapping names to documented functions."""

    required_arguments = 1
    option_spec = {
        "flag": directives.unchanged,
        "flag-label": directives.unchanged,
    }

    def rst_lines(self):
        registry = _import_object(self.arguments[0])
        flagged = (
            set(_import_object(self.options["flag"]))
            if "flag" in self.options
            else None
        )
        label = self.options.get("flag-label", "flagged")
        lines = []
        for name, func in registry.items():
            target = f"{func.__module__}.{func.__qualname__}"
            summary = _summary(func.__doc__)
            item = f"- :func:`{name} <{target}>`" + (f": {summary}" if summary else "")
            if flagged is not None and name in flagged:
                item += f" *({label})*"
            lines.append(item)
        return lines + [""]


def setup(app):
    app.setup_extension("sphinx_design")  # badges for the tags
    app.add_config_value("benchopt_source_url", None, "env")
    app.add_config_value("benchopt_group_titles", None, "env")
    app.add_directive("benchopt-interface", InterfaceDirective)
    app.add_directive("benchopt-components", ComponentsDirective)
    app.add_directive("benchopt-registry", RegistryDirective)
    return {"version": "0.1", "parallel_read_safe": True}
