"""Python extractor built on the stdlib ``ast`` module.

Full-fidelity structural extraction: modules, classes, functions, methods,
imports (with alias tracking), inheritance, decorators, and call sites.

Call sites are captured *receiver-aware*: ``import helper; helper.transform()``
records a RawCall with ``module='helper'`` resolved through the file's import
table — the exact case graphify documents as unresolvable in its
symbol_resolution.py. The linker turns these into EXTRACTED edges when the
target module is in the corpus.
"""

from __future__ import annotations

import ast

from ..ids import node_key
from ..store import EdgeRec, NodeRec
from .base import Extraction, RawCall, RawImport, make_chunks


def _sig(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    try:
        args = ast.unparse(fn.args)
    except Exception:
        args = "..."
    ret = ""
    if fn.returns is not None:
        try:
            ret = f" -> {ast.unparse(fn.returns)}"
        except Exception:
            pass
    prefix = "async def" if isinstance(fn, ast.AsyncFunctionDef) else "def"
    return f"{prefix} {fn.name}({args}){ret}"


def _base_name(expr: ast.expr) -> str | None:
    if isinstance(expr, ast.Name):
        return expr.id
    if isinstance(expr, ast.Attribute):
        parts = []
        cur: ast.expr = expr
        while isinstance(cur, ast.Attribute):
            parts.append(cur.attr)
            cur = cur.value
        if isinstance(cur, ast.Name):
            parts.append(cur.id)
            return ".".join(reversed(parts))
    if isinstance(expr, ast.Subscript):  # Generic[T] bases
        return _base_name(expr.value)
    return None


class _Visitor(ast.NodeVisitor):
    def __init__(self, rel: str, lines: list[str]):
        self.rel = rel
        self.lines = lines
        self.ex = Extraction()
        self.module_key = node_key(rel)
        # import tables for receiver resolution
        self.mod_alias: dict[str, str] = {}      # alias -> dotted module
        self.sym_import: dict[str, tuple[str, str, int]] = {}  # alias -> (module, symbol, rel_level)
        self.local_defs: set[str] = set()        # top-level def/class names
        self.class_stack: list[str] = []
        self.func_stack: list[str] = []
        # var -> class name for `x = ClassName(...)` receiver typing (per scope, flat & conservative)
        self.var_types: dict[str, str] = {}
        self.guard_depth = 0                      # inside try: bodies

    # -- helpers -------------------------------------------------------------
    def _qual(self, name: str) -> str:
        return ".".join([*self.class_stack, *self.func_stack, name])

    def _scope_key(self) -> str:
        if self.func_stack or self.class_stack:
            return node_key(self.rel, ".".join([*self.class_stack, *self.func_stack]))
        return self.module_key

    def _add_contains(self, child_key: str, line: int) -> None:
        self.ex.edges.append(EdgeRec(self._scope_key(), child_key, "contains",
                                     "EXTRACTED", 1.0, 1.0, self.rel, line))

    # -- imports ---------------------------------------------------------------
    def visit_Import(self, node: ast.Import) -> None:
        for a in node.names:
            alias = a.asname or a.name.split(".")[0]
            self.mod_alias[alias] = a.name
            self.ex.raw_imports.append(RawImport(self.rel, a.name, None, a.asname, node.lineno))

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        mod = node.module or ""
        for a in node.names:
            if a.name == "*":
                continue
            alias = a.asname or a.name
            self.sym_import[alias] = (mod, a.name, node.level)
            self.ex.raw_imports.append(
                RawImport(self.rel, mod, a.name, a.asname, node.lineno, node.level))

    # -- definitions -------------------------------------------------------------
    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        qual = self._qual(node.name)
        key = node_key(self.rel, qual)
        end = node.end_lineno or node.lineno
        doc = ast.get_docstring(node)
        self.ex.nodes.append(NodeRec(key, node.name, "class", self.rel,
                                     node.lineno, end, f"class {node.name}", doc))
        self._add_contains(key, node.lineno)
        if not self.class_stack and not self.func_stack:
            self.local_defs.add(node.name)
        for base in node.bases:
            bn = _base_name(base)
            if bn:
                self.ex.raw_calls.append(RawCall(key, bn.split(".")[-1],
                                                 module=self._module_of(bn),
                                                 cls="__inherits__",
                                                 file=self.rel, line=node.lineno))
        self.class_stack.append(node.name)
        self.generic_visit(node)
        self.class_stack.pop()

    def _visit_func(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        qual = self._qual(node.name)
        key = node_key(self.rel, qual)
        end = node.end_lineno or node.lineno
        kind = "method" if self.class_stack and not self.func_stack else "function"
        doc = ast.get_docstring(node)
        self.ex.nodes.append(NodeRec(key, node.name, kind, self.rel,
                                     node.lineno, end, _sig(node), doc))
        self._add_contains(key, node.lineno)
        if not self.class_stack and not self.func_stack:
            self.local_defs.add(node.name)
        for dec in node.decorator_list:
            dn = _base_name(dec if not isinstance(dec, ast.Call) else dec.func)
            if dn:
                self.ex.raw_calls.append(RawCall(key, dn.split(".")[-1],
                                                 module=self._module_of(dn),
                                                 file=self.rel, line=node.lineno))
        self.ex.chunks.extend(make_chunks(key, self.rel, self.lines, node.lineno, end))
        self.func_stack.append(node.name)
        saved_types = self.var_types
        self.var_types = dict(saved_types)
        self.generic_visit(node)
        self.var_types = saved_types
        self.func_stack.pop()

    visit_FunctionDef = _visit_func
    visit_AsyncFunctionDef = _visit_func

    # -- assignments (receiver typing + module-level constants) --------------
    def _module_constant(self, target: ast.expr, node: ast.stmt) -> None:
        """Module-level ``NAME = ...`` becomes a `constant` node with a chunk.

        A function passage is not self-contained without the module globals
        it references (comprehension-audit behavioral tier: `_query_terms`
        was unsimulatable because `_WORD_RE` had no node to pack). The
        retriever packs these as the anchor's dependency closure.
        """
        if self.class_stack or self.func_stack or not isinstance(target, ast.Name):
            return
        name = target.id
        end = node.end_lineno or node.lineno
        if name.startswith("__") or end - node.lineno > 20:
            return
        key = node_key(self.rel, name)
        first = self.lines[node.lineno - 1].strip()
        self.ex.nodes.append(NodeRec(key, name, "constant", self.rel,
                                     node.lineno, end, first[:80], None))
        self._add_contains(key, node.lineno)
        self.ex.chunks.extend(
            make_chunks(key, self.rel, self.lines, node.lineno, end))

    def visit_Assign(self, node: ast.Assign) -> None:
        if (isinstance(node.value, ast.Call)
                and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)):
            cn = _base_name(node.value.func)
            if cn and (cn in self.local_defs or cn in self.sym_import or cn[:1].isupper()):
                self.var_types[node.targets[0].id] = cn.split(".")[-1]
        if len(node.targets) == 1:
            self._module_constant(node.targets[0], node)
        self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if node.value is not None:
            self._module_constant(node.target, node)
        self.generic_visit(node)

    # -- calls -------------------------------------------------------------------
    def _module_of(self, dotted: str) -> str | None:
        """Resolve the leading segment of a dotted name through import tables."""
        head = dotted.split(".")[0]
        if head in self.mod_alias:
            base = self.mod_alias[head]
            rest = dotted.split(".")[1:-1]  # middle segments extend the module path
            return ".".join([base, *rest]) if rest else base
        if head in self.sym_import:
            mod, sym, level = self.sym_import[head]
            return ("." * level) + (f"{mod}.{sym}" if mod else sym)
        return None

    def visit_Try(self, node: ast.Try) -> None:
        # only the try BODY is guarded; handlers/else/finally propagate
        self.guard_depth += 1
        for child in node.body:
            self.visit(child)
        self.guard_depth -= 1
        for part in (node.handlers, node.orelse, node.finalbody):
            for child in part:
                self.visit(child)

    visit_TryStar = visit_Try

    def visit_Call(self, node: ast.Call) -> None:
        caller = self._scope_key()
        before = len(self.ex.raw_calls)
        fn = node.func
        if isinstance(fn, ast.Name):
            name = fn.id
            if name in self.sym_import:
                mod, sym, level = self.sym_import[name]
                self.ex.raw_calls.append(RawCall(caller, sym, module=("." * level) + mod,
                                                 file=self.rel, line=node.lineno))
            elif name in self.mod_alias:
                pass  # calling a module object; not a symbol call
            else:
                # local or builtin; linker checks local defs first, then bails
                self.ex.raw_calls.append(RawCall(caller, name, file=self.rel, line=node.lineno))
        elif isinstance(fn, ast.Attribute):
            attr = fn.attr
            recv = fn.value
            if isinstance(recv, ast.Name):
                rid = recv.id
                if rid in self.mod_alias or rid in self.sym_import:
                    dotted = f"{rid}.{attr}"
                    self.ex.raw_calls.append(RawCall(caller, attr,
                                                     module=self._module_of(dotted),
                                                     file=self.rel, line=node.lineno))
                elif rid == "self" and self.class_stack:
                    self.ex.raw_calls.append(RawCall(caller, attr, cls=self.class_stack[-1],
                                                     file=self.rel, line=node.lineno))
                elif rid in self.var_types:
                    self.ex.raw_calls.append(RawCall(caller, attr, cls=self.var_types[rid],
                                                     file=self.rel, line=node.lineno))
            elif isinstance(recv, ast.Attribute):
                dotted = _base_name(fn)
                if dotted:
                    mod = self._module_of(dotted)
                    if mod:
                        self.ex.raw_calls.append(RawCall(caller, attr, module=mod,
                                                         file=self.rel, line=node.lineno))
        if self.guard_depth:
            for rc in self.ex.raw_calls[before:]:
                rc.guarded = True
        self.generic_visit(node)


def extract(rel: str, text: str) -> Extraction:
    lines = text.splitlines()
    try:
        tree = ast.parse(text)
    except SyntaxError:
        ex = Extraction()
        name = rel.rsplit("/", 1)[-1]
        ex.nodes.append(NodeRec(node_key(rel), name, "module", rel, 1, len(lines),
                                None, "unparseable: syntax error"))
        ex.chunks.extend(make_chunks(node_key(rel), rel, lines, 1, min(len(lines), 200)))
        return ex

    v = _Visitor(rel, lines)
    name = rel.rsplit("/", 1)[-1]
    doc = ast.get_docstring(tree)
    v.ex.nodes.append(NodeRec(v.module_key, name, "module", rel, 1, len(lines),
                              None, doc))
    if doc:
        # docstring chunk anchored to the module node
        end = min(len(lines), doc.count("\n") + 3)
        v.ex.chunks.extend(make_chunks(v.module_key, rel, lines, 1, end))
    v.visit(tree)
    return v.ex
