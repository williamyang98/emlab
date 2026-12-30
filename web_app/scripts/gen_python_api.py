"""Writes the `em_lab` API reference for the docs site, one Markdown page per public module.

It reads the package's sources and type stubs without importing them, so it needs neither a build of
the extension nor anything outside the standard library. Run it through `npm run build:pydocs`.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "engine" / "em_lab_py" / "python" / "em_lab"
OUTPUT = ROOT / "web_app" / "docs" / "python" / "api"

#: Special methods worth a line in a class's description, and that line.
PROTOCOLS = {
    "__await__": "Can be awaited.",
    "__enter__": "Works in a `with` block.",
    "__len__": "Has a `len()`.",
    "__contains__": "Supports `in`.",
}


@dataclass
class Module:
    """A public module: where its names are defined, in the order of its `__all__`."""

    name: str
    doc: str
    names: dict[str, ast.stmt] = field(default_factory=dict)
    aliases: dict[str, tuple[ast.stmt, str]] = field(default_factory=dict)


def source_of(dotted: str) -> Path:
    """The file that describes a module of the package: its stub if it has one."""
    base = PACKAGE.joinpath(*dotted.split(".")) if dotted else PACKAGE
    for path in (base.with_suffix(".pyi"), base.with_suffix(".py"), base / "__init__.py"):
        if path.is_file():
            return path
    raise FileNotFoundError(f"no source for em_lab.{dotted}")


def parse(dotted: str) -> ast.Module:
    return ast.parse(source_of(dotted).read_text(encoding="utf-8"))


def public_names(tree: ast.Module) -> list[str]:
    for node in tree.body:
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "__all__":
            return list(ast.literal_eval(node.value))
    raise ValueError("a public module needs an `__all__`")


def definitions(tree: ast.Module) -> dict[str, ast.stmt]:
    """Classes, functions and annotated names of a module. The first overload stands for all."""
    found: dict[str, ast.stmt] = {}
    for node in tree.body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            found.setdefault(node.name, node)
        elif isinstance(node, ast.AnnAssign):
            found[ast.unparse(node.target)] = node
        elif isinstance(node, ast.Assign):
            found[ast.unparse(node.targets[0])] = node
    return found


def imports(tree: ast.Module, dotted: str, is_package: bool) -> dict[str, tuple[str, str]]:
    """Names a module imports from the package: `{name: (module, name there)}`."""
    parts = dotted.split(".") if dotted else []
    found = {}
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.level:
            up = node.level - (1 if is_package else 0)
            origin = parts[: len(parts) - up] + (node.module.split(".") if node.module else [])
            for alias in node.names:
                found[alias.asname or alias.name] = (".".join(origin), alias.name)
    return found


def find(dotted: str, name: str) -> tuple[str, ast.stmt]:
    """Follows imports to where `name` of a module is defined: `(module, node)`."""
    tree = parse(dotted)
    node = definitions(tree).get(name)
    if node is not None:
        return dotted, node
    is_package = source_of(dotted).stem == "__init__"
    try:
        origin, original = imports(tree, dotted, is_package)[name]
    except KeyError:
        raise ValueError(f"em_lab.{dotted}.{name} is exported but not defined") from None
    return find(origin, original)


def is_alias(node: ast.stmt) -> bool:
    """Whether a statement names a type for annotations: `X = Literal[...]` or a `TypeAlias`."""
    if isinstance(node, ast.AnnAssign):
        return ast.unparse(node.annotation) == "TypeAlias"
    return isinstance(node, ast.Assign) and ast.unparse(node.value).startswith("Literal[")


def following_doc(tree: ast.Module, node: ast.stmt) -> str:
    """The string literal right after a constant or alias, which documents it."""
    index = tree.body.index(node) + 1
    if index < len(tree.body):
        after = tree.body[index]
        if isinstance(after, ast.Expr) and isinstance(after.value, ast.Constant):
            return str(after.value.value)
    return ""


def load(name: str) -> Module:
    tree = parse(name)
    module = Module(name, ast.get_docstring(tree) or "")
    origins = []
    for public in public_names(tree):
        origin, node = find(name, public)
        module.names[public] = node
        if origin not in origins:
            origins.append(origin)
    for origin in origins:
        other = parse(origin)
        for alias, node in definitions(other).items():
            if is_alias(node) and not alias.startswith("_"):
                module.aliases[alias] = (node, following_doc(other, node))
    return module


class Writer:
    """Renders modules, linking the names of classes and modules it knows."""

    def __init__(self, modules: list[Module]) -> None:
        self.modules = {m.name for m in modules}
        self.members: set[tuple[str, str, str]] = set()
        self.classes: dict[str, list[str]] = {}
        for module in modules:
            for name, node in module.names.items():
                if isinstance(node, ast.ClassDef):
                    self.classes.setdefault(name, []).append(module.name)
                    for item in node.body:
                        if isinstance(item, ast.FunctionDef) and not is_property(item):
                            self.members.add((module.name, name, item.name))

    def target(self, code: str, module: str) -> str | None:
        """Where a piece of inline code on `module`'s page links to: a module, class or method."""
        code = code.removesuffix("()")
        scope = module
        if code.startswith("em_lab."):
            rest = code.removeprefix("em_lab.")
            if rest in self.modules:
                return f"./{rest}.md"
            head, _, code = rest.partition(".")
            if head not in self.modules:
                return None
            scope = head
        owner, _, member = code.partition(".")
        homes = self.classes.get(owner, [])
        if not homes or (scope not in homes and len(homes) > 1):
            return None
        home = scope if scope in homes else homes[0]
        page = "" if home == module else f"./{home}.md"
        method = (home, owner, member) in self.members
        return f"{page}#{owner.lower()}" + (f"-{member}" if method else "")  # or its class's table

    def text(self, doc: str, module: str, own: str = "") -> str:
        """A docstring as Markdown: code linked, and everything else kept from Vue and MathJax."""
        doc = re.sub(r":\w+:`([^`]+)`", r"`\1`", doc)  # Sphinx roles
        doc = re.sub(r"(?<!`)``(?!`)", "`", doc)
        pieces = re.split(r"(```.*?```|`[^`]+`)", doc, flags=re.DOTALL)
        out = []
        for piece in pieces:
            if piece.startswith("```"):
                out.append(piece)
            elif len(piece) > 2 and piece.startswith("`"):
                code = " ".join(piece[1:-1].split())
                link = self.target(code, module) if code != own else None
                out.append(f"[`{code}`]({link})" if link else f"`{code}`")
            else:
                out.append(re.sub(r"([<$*_{|])", lambda m: ESCAPES[str(m[1])], piece))
        return "".join(out)

    def cell(self, doc: str, module: str) -> str:
        """`text` on one line of a table, where code may not contain a bare `|` either."""
        text = " ".join(self.text(doc, module).split())
        return re.sub(r"(?<!\\)\|", r"\\|", text.replace("&#124;", "|"))

    def annotation(self, node: ast.expr | None, module: str) -> str:
        if node is None:
            return ""
        code = ast.unparse(node)
        known = [n for n in re.findall(r"[A-Za-z_]\w*", code) if self.target(n, module)]
        link = self.target(known[0], module) if len(set(known)) == 1 else None
        code = "`" + code.replace("|", r"\|") + "`"
        return f"[{code}]({link})" if link else code

    def module(self, module: Module) -> str:
        out = [f"# em_lab.{module.name}", self.text(module.doc, module.name)]
        values = []
        for name, node in module.names.items():
            if isinstance(node, (ast.AnnAssign, ast.Assign)) and not is_alias(node):
                kind = node.annotation if isinstance(node, ast.AnnAssign) else None
                values.append(f"| `{name}` | {self.annotation(kind, module.name)} |")
        class_anchors = {
            name.lower() for name, node in module.names.items() if isinstance(node, ast.ClassDef)
        }
        for name, node in module.names.items():
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                anchor = f"fn-{slug(name)}" if name.lower() in class_anchors else slug(name)
                out += [f"## {name} {{#{anchor}}}", *self.function(node, module.name)]
        for name, node in module.names.items():
            if isinstance(node, ast.ClassDef):
                out += self.klass(node, module.name)
        if values:
            out += ["## Constants {#constants}", "\n".join(["| Name | Type |", "| --- | --- |", *values])]
        if module.aliases:
            out.append("## Types {#types}\n\nNames for the annotations above. They exist only for type checkers.")
            for name, (node, doc) in module.aliases.items():
                value = node.value if isinstance(node, (ast.Assign, ast.AnnAssign)) else None
                assert value is not None
                out.append(code_block(wrap_union(name, value)))
                if doc:
                    out.append(self.text(doc, module.name))
        return "\n\n".join(part for part in out if part) + "\n"

    def function(self, node: ast.FunctionDef | ast.AsyncFunctionDef, module: str) -> list[str]:
        return [code_block(signature(node)), self.text(ast.get_docstring(node) or "", module)]

    def klass(self, node: ast.ClassDef, module: str) -> list[str]:
        anchor = node.name.lower()
        methods = [n for n in node.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
        out = [f"## {node.name} {{#{anchor}}}"]
        out.append(self.text(ast.get_docstring(node) or "", module, own=node.name))
        out.append(" ".join(text for name, text in PROTOCOLS.items() if any(m.name == name for m in methods)))
        decorator = next((d for d in map(ast.unparse, node.decorator_list) if d.startswith("dataclass")), None)
        if decorator:
            fields = [n for n in node.body if isinstance(n, ast.AnnAssign)]
            parts = [ast.unparse(n) for n in fields]
            out.append(code_block(call(node.name, parts, "")))
        for method in methods:
            if method.name in ("__init__", "__new__"):
                out += [code_block(signature(method, node.name)), self.text(ast.get_docstring(method) or "", module)]

        settable = {m.name for m in methods if any(ast.unparse(d).endswith(".setter") for d in m.decorator_list)}
        rows: list[tuple[str, ast.expr | None, str, bool]] = []
        for item in node.body:
            if isinstance(item, ast.AnnAssign):
                rows.append((ast.unparse(item.target), item.annotation, "", "frozen" not in (decorator or "")))
            elif isinstance(item, ast.FunctionDef) and is_property(item):
                rows.append((item.name, item.returns, ast.get_docstring(item) or "", item.name in settable))
        if rows:
            notes = any(doc or can_set for *_, doc, can_set in rows)
            table = ["| Property | Type | |", "| --- | --- | --- |"] if notes else ["| Property | Type |", "| --- | --- |"]
            for name, kind, doc, can_set in rows:
                note = " ".join(filter(None, [self.cell(doc, module), "Can be set." if can_set else ""]))
                table.append(f"| `{name}` | {self.annotation(kind, module)} |" + (f" {note} |" if notes else ""))
            out.append("\n".join(table))

        shown: dict[str, list[ast.FunctionDef | ast.AsyncFunctionDef]] = {}
        for method in methods:
            decorators = {ast.unparse(d) for d in method.decorator_list}
            if method.name.startswith("_") or is_property(method) or any(d.endswith(".setter") for d in decorators):
                continue
            shown.setdefault(method.name, []).append(method)
        for name, overloads in shown.items():
            out.append(f"### {name} {{#{anchor}-{slug(name)}}}")
            out.append(code_block("\n".join(signature(m) for m in overloads)))
            out.append(self.text(next((d for m in overloads if (d := ast.get_docstring(m))), ""), module))
        return out


ESCAPES = {"<": "&lt;", "$": "&#36;", "*": r"\*", "_": r"\_", "{": "&#123;", "|": "&#124;"}


def is_property(node: ast.stmt) -> bool:
    decorators = [ast.unparse(d) for d in getattr(node, "decorator_list", [])]
    return "property" in decorators


def slug(name: str) -> str:
    """The anchor of a name. VitePress turns the underscores of a link into dashes, but not those of an anchor."""
    return name.lower().replace("_", "-")


def code_block(code: str) -> str:
    return f"```python\n{code}\n```"


def wrap_union(name: str, value: ast.expr) -> str:
    """`name = value`, with a long `Literal` or union split over lines."""
    code = f"{name} = {ast.unparse(value)}"
    if len(code) <= 90 or not isinstance(value, ast.Subscript):
        return code
    items = value.slice.elts if isinstance(value.slice, ast.Tuple) else [value.slice]
    lines, line = [], "   "
    for item in (ast.unparse(i) for i in items):
        if len(line) + len(item) > 86:
            lines.append(line)
            line = "   "
        line += f" {item},"
    return "\n".join([f"{name} = {ast.unparse(value.value)}[", *lines, line, "]"])


def signature(node: ast.FunctionDef | ast.AsyncFunctionDef, constructor: str | None = None) -> str:
    """A `def` line without `self`, on several lines if it is long. `constructor` names a class whose
    `__init__` or `__new__` this is."""
    arguments = node.args
    static = any(ast.unparse(d) == "staticmethod" for d in node.decorator_list)
    defaults = [None] * (len(arguments.posonlyargs + arguments.args) - len(arguments.defaults)) + arguments.defaults
    parts = []
    for argument, default in zip(arguments.posonlyargs + arguments.args, defaults, strict=True):
        if argument.arg in ("self", "cls"):
            continue
        parts.append(parameter(argument, default))
    if arguments.vararg:
        parts.append("*" + parameter(arguments.vararg, None))
    elif arguments.kwonlyargs:
        parts.append("*")
    for argument, default in zip(arguments.kwonlyargs, arguments.kw_defaults, strict=True):
        parts.append(parameter(argument, default))

    if constructor:
        head, tail = constructor, ""
    else:
        head = ("async " if isinstance(node, ast.AsyncFunctionDef) else "") + f"def {node.name}"
        tail = f" -> {ast.unparse(node.returns)}" if node.returns else ""
    return ("@staticmethod\n" if static else "") + call(head, parts, tail)


def call(head: str, parts: list[str], tail: str) -> str:
    one_line = f"{head}({', '.join(parts)}){tail}"
    if len(one_line) <= 90:
        return one_line
    return head + "(\n" + "".join(f"    {part},\n" for part in parts) + ")" + tail


def parameter(argument: ast.arg, default: ast.expr | None) -> str:
    text = argument.arg
    if argument.annotation:
        text += f": {ast.unparse(argument.annotation)}"
    if default is not None:
        text += (" = " if argument.annotation else "=") + ast.unparse(default)
    return text


def main() -> None:
    package = parse("")
    modules = [load(name) for name in [*public_names(package), "ui"]]
    writer = Writer(modules)

    # Replace the pages rather than the folder, which a dev server may be watching
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for old in OUTPUT.glob("*.md"):
        old.unlink()
    for module in modules:
        text = "---\noutline: [2, 3]\neditLink: false\n---\n\n" + writer.module(module)
        (OUTPUT / f"{module.name}.md").write_text(text, encoding="utf-8", newline="\n")
    intro = writer.text(ast.get_docstring(package) or "", "")
    note = (
        "In signatures, `...` stands for a default that is computed: the docstring says from what, or"
        " the constant is listed on the page."
    )
    (OUTPUT / "index.md").write_text(f"# API reference\n\n{intro}\n\n{note}\n", encoding="utf-8", newline="\n")
    print(f"Wrote {len(modules) + 1} pages to {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
