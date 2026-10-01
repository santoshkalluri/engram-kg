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
import builtins
from collections import ChainMap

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


_SCOPE_NODES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef,
                ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)


def _bindings(scope: ast.AST) -> set[str]:
    """Names bound locally in a function / lambda / comprehension scope:
    parameters, assignment / for / with / except / import targets, walrus.
    Nested scopes are not entered. `global`/`nonlocal` names are not local."""
    bound: set[str] = set()
    declared_outer: set[str] = set()
    args = getattr(scope, "args", None)
    if isinstance(args, ast.arguments):
        for a in (*args.posonlyargs, *args.args, *args.kwonlyargs):
            bound.add(a.arg)
        for a in (args.vararg, args.kwarg):
            if a is not None:
                bound.add(a.arg)
    if isinstance(scope, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
        roots = [g.target for g in scope.generators]
    elif isinstance(scope, ast.Lambda):
        roots = []
    else:
        roots = list(getattr(scope, "body", []))
    stack = list(roots)
    while stack:
        n = stack.pop()
        if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)):
            bound.add(n.id)
        elif isinstance(n, ast.ExceptHandler) and n.name:
            bound.add(n.name)
        # imports are not listed here: the scoped import tables track them and
        # resolve them to their real target
        elif isinstance(n, (ast.Global, ast.Nonlocal)):
            declared_outer.update(n.names)
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(n.name)                 # a nested def binds its name here
            stack.extend(n.decorator_list)
            continue                          # ...but its body is its own scope
        if isinstance(n, _SCOPE_NODES):
            continue
        stack.extend(ast.iter_child_nodes(n))
    return bound - declared_outer


class _Visitor(ast.NodeVisitor):
    def __init__(self, rel: str, lines: list[str]):
        self.rel = rel
        self.lines = lines
        self.ex = Extraction()
        self.module_key = node_key(rel)
        # import tables for receiver resolution
        # import tables are SCOPED: an import inside a function binds only
        # there (ChainMap: writes go to the innermost scope, reads fall back)
        self.mod_alias: ChainMap = ChainMap({})          # alias -> dotted module
        self.sym_import: ChainMap = ChainMap({})         # alias -> (module, symbol, rel_level)
        self.sym_alts: dict[str, list[tuple[str, str, int]]] = {}  # module-level alternatives
        self.local_alts: ChainMap = ChainMap({})          # function-scope alternatives
        self.try_depth = 0
        self.branch_depth = 0
        self.local_defs: set[str] = set()        # top-level def/class names
        self.local_funcs: set[str] = set()       # top-level def names only
        self.local_classes: set[str] = set()     # top-level class names
        self.class_stack: list[str] = []
        self.func_stack: list[str] = []
        # var -> class name for `x = ClassName(...)` receiver typing (per scope, flat & conservative)
        self.var_types: dict[str, str] = {}
        self.typed_targets: set[int] = set()     # Name nodes typed by `x = Cls()`
        self.class_entry_types: list = []        # var types visible where a class starts
        self.scope_kinds: list[str] = []         # "class" / "func", innermost last
        self.emitted: set[str] = set()           # node keys already used
        self.key_stack: list[str] = []           # keys of the enclosing defs
        self.local_redirect: dict[str, str] = {}  # redefined name -> `name@LINE` key
        self.first_def: dict[str, int] = {}      # module-level name -> line of 1st def
        self.guard_depth = 0                      # inside try: bodies
        self.call_funcs: set[int] = set()         # id() of Call.func nodes: called, not referenced
        self.bound_stack: list[set[str]] = []     # local names of enclosing function scopes
        self.nested_stack: list[set[str]] = []    # nested def/class names per function scope
        self.var_origin: dict[str, str | None] = {}   # var -> module its class came from

    # -- helpers -------------------------------------------------------------
    def _def_name(self, name: str, line: int) -> str:
        """Key name of the module-level def of `name` at `line`."""
        first = self.first_def.get(name)
        return name if first is None or first == line or not line else f"{name}@{line}"

    def _unique_key(self, qual: str, line: int) -> str:
        """`if win: def helper() / else: def helper()` (or a redefinition):
        the first definition owns the plain key, later ones `helper@LINE`."""
        key = node_key(self.rel, qual)
        if key in self.emitted:
            key = node_key(self.rel, f"{qual}@{line}")
        self.emitted.add(key)
        return key

    def _qual(self, name: str) -> str:
        return ".".join([*self.class_stack, *self.func_stack, name])

    def _scope_key(self) -> str:
        # the ACTUAL key of the enclosing def (`helper@7` for a second definition)
        return self.key_stack[-1] if self.key_stack else self.module_key

    def _add_contains(self, child_key: str, line: int) -> None:
        self.ex.edges.append(EdgeRec(self._scope_key(), child_key, "contains",
                                     "EXTRACTED", 1.0, 1.0, self.rel, line))

    # -- imports ---------------------------------------------------------------
    def visit_Import(self, node: ast.Import) -> None:
        if not self.func_stack and not self.class_stack:
            for a in node.names:              # bindings come from the module pre-pass
                self.ex.raw_imports.append(RawImport(self.rel, a.name, None, a.asname,
                                                     node.lineno))
            return
        for a in node.names:
            # `import a.b.c` binds `a` (attribute access walks a.b.c);
            # `import a.b as x` binds x to a.b
            alias = a.asname or a.name.split(".")[0]
            self.mod_alias[alias] = a.name if a.asname else a.name.split(".")[0]
            self.ex.raw_imports.append(RawImport(self.rel, a.name, None, a.asname, node.lineno))

    def _bind_symbol(self, alias: str, target: tuple[str, str, int]) -> None:
        current = self.sym_import.maps[0].get(alias)
        if current is not None and current != target and self.branch_depth:
            # `try: from fast import f / except ImportError: from slow import f`
            alts = self.local_alts.maps[0].setdefault(alias, [current])
            if target not in alts:
                alts.append(target)
        self.sym_import[alias] = target

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        mod = node.module or ""
        module_level = not self.func_stack and not self.class_stack
        for a in node.names:
            if a.name == "*":
                # `from .impl import *`: recorded so the linker can follow it
                self.ex.raw_imports.append(
                    RawImport(self.rel, mod, "*", None, node.lineno, node.level))
                continue
            alias = a.asname or a.name
            if not module_level:              # module bindings: see _final_bindings
                self._bind_symbol(alias, (mod, a.name, node.level))
            self.ex.raw_imports.append(
                RawImport(self.rel, mod, a.name, a.asname, node.lineno, node.level))

    # -- definitions -------------------------------------------------------------
    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        qual = self._qual(node.name)
        key = self._unique_key(qual, node.lineno)
        end = node.end_lineno or node.lineno
        doc = ast.get_docstring(node)
        self.ex.nodes.append(NodeRec(key, node.name, "class", self.rel,
                                     node.lineno, end, f"class {node.name}", doc))
        self._add_contains(key, node.lineno)
        if not self.class_stack and not self.func_stack:
            self.local_defs.add(node.name)
        for dec in node.decorator_list:
            self.call_funcs.add(id(dec))
        for base in node.bases:
            bn = _base_name(base)
            if bn:
                self.ex.raw_calls.append(RawCall(key, bn.split(".")[-1],
                                                 module=self._module_of(bn),
                                                 cls="__inherits__",
                                                 file=self.rel, line=node.lineno))
        self.class_stack.append(node.name)
        saved_types, saved_origin = dict(self.var_types), dict(self.var_origin)
        self.class_entry_types.append((saved_types, saved_origin))
        self.scope_kinds.append("class")
        self.key_stack.append(key)
        self.generic_visit(node)
        self.key_stack.pop()
        self.scope_kinds.pop()
        self.class_entry_types.pop()
        self.var_types, self.var_origin = saved_types, saved_origin  # class body ends
        self.class_stack.pop()

    def _visit_func(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        qual = self._qual(node.name)
        key = self._unique_key(qual, node.lineno)
        end = node.end_lineno or node.lineno
        kind = "method" if self.class_stack and not self.func_stack else "function"
        doc = ast.get_docstring(node)
        self.ex.nodes.append(NodeRec(key, node.name, kind, self.rel,
                                     node.lineno, end, _sig(node), doc))
        self._add_contains(key, node.lineno)
        if not self.class_stack and not self.func_stack:
            self.local_defs.add(node.name)
            self.local_funcs.add(node.name)
        for dec in node.decorator_list:
            self.call_funcs.add(id(dec))          # applying a decorator is a call
            dn = _base_name(dec if not isinstance(dec, ast.Call) else dec.func)
            if dn:
                self.ex.raw_calls.append(RawCall(key, dn.split(".")[-1],
                                                 module=self._module_of(dn),
                                                 file=self.rel, line=node.lineno))
        self.ex.chunks.extend(make_chunks(key, self.rel, self.lines, node.lineno, end))
        self.func_stack.append(node.name)
        saved_types, saved_origin = self.var_types, self.var_origin
        if self.scope_kinds and self.scope_kinds[-1] == "class":
            # a method sees the ENCLOSING scope, never the class body's names
            base_t, base_o = self.class_entry_types[-1]
        else:
            base_t, base_o = saved_types, saved_origin
        self.var_types, self.var_origin = dict(base_t), dict(base_o)
        local_names = _bindings(node)
        for name in local_names:               # `def save(db):` is not the module's `db`
            self.var_types.pop(name, None)
            self.var_origin.pop(name, None)
        args = node.args
        for a in args.posonlyargs + args.args + args.kwonlyargs:
            self._annotate(a.arg, a.annotation)
        self.bound_stack.append(local_names)
        self.nested_stack.append(_nested_defs(node.body))
        self.mod_alias = self.mod_alias.new_child()
        self.sym_import = self.sym_import.new_child()
        self.local_alts = self.local_alts.new_child()
        self.scope_kinds.append("func")
        self.key_stack.append(key)
        self.generic_visit(node)
        self.key_stack.pop()
        self.scope_kinds.pop()
        self.local_alts = self.local_alts.parents
        self.sym_import = self.sym_import.parents
        self.mod_alias = self.mod_alias.parents
        self.nested_stack.pop()
        self.bound_stack.pop()
        self.var_types, self.var_origin = saved_types, saved_origin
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
        typed = False
        if (isinstance(node.value, ast.Call)
                and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)):
            cn = _base_name(node.value.func)
            leaf = (cn or "").split(".")[-1]
            # only a CLASS call types the variable (`s = make()` is not a class)
            if cn and (cn in self.local_classes or (leaf[:1].isupper() and (
                    cn in self.sym_import or "." in cn or cn not in self.local_funcs))):
                var = node.targets[0].id
                # where the class comes from: `from requests import Session`
                # must never be typed as the repo's own db.session.Session
                origin = self._module_of(cn) if "." in cn or cn in self.sym_import else None
                self._type_var(var, cn.split(".")[-1], origin)
                self.typed_targets.add(id(node.targets[0]))
                typed = True
        if len(node.targets) == 1:
            self._module_constant(node.targets[0], node)
        self.generic_visit(node)

    def _annotate(self, var: str, ann: ast.expr | None) -> None:
        """`s: Shape` — an instance of Shape OR ANY SUBCLASS: typed like `self`
        (the linker adds overrides as INFERRED candidates)."""
        if ann is None or var in ("self", "cls"):
            return
        cn = _base_name(ann)
        leaf = (cn or "").split(".")[-1]
        if not cn or not leaf[:1].isupper() or (cn not in self.local_classes
                                                and cn not in self.sym_import and "." not in cn):
            return                                # Optional[...], "Fwd", builtins: unknown
        origin = self._module_of(cn) if "." in cn or cn in self.sym_import else None
        self.var_types[var] = f"self:{leaf}"
        self.var_origin[var] = origin

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if node.value is not None:
            self._module_constant(node.target, node)
        self.generic_visit(node)                 # the Store untypes the target ...
        if isinstance(node.target, ast.Name):
            self._annotate(node.target.id, node.annotation)   # ... the annotation types it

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
        self.try_depth += 1
        try:
            self._visit_try(node)
        finally:
            self.try_depth -= 1

    def _visit_try(self, node: ast.Try) -> None:
        self.branch_depth += 1
        try:
            self._visit_try_inner(node)
        finally:
            self.branch_depth -= 1

    def _visit_try_inner(self, node: ast.Try) -> None:
        self.guard_depth += 1
        for child in node.body:
            self.visit(child)
        self.guard_depth -= 1
        for part in (node.handlers, node.orelse, node.finalbody):
            for child in part:
                self.visit(child)

    visit_TryStar = visit_Try

    # -- references: a function used as a VALUE (callback, dispatch table) ----
    def _type_var(self, var: str, cls: str | None, origin: str | None) -> None:
        """Record what `var` holds. Inside an if/try branch an earlier binding
        stays possible (alternatives); sequential code replaces it."""
        if self.branch_depth and var in self.var_types:
            prev = self.var_types[var]
            choices = prev if isinstance(prev, list) else [(prev, self.var_origin.get(var))]
            new = (cls or "?", origin)
            if new not in choices:
                choices = choices + [new]
            self.var_types[var] = choices
            return
        if cls is None:
            self.var_types.pop(var, None)
            self.var_origin.pop(var, None)
        else:
            self.var_types[var] = cls
            self.var_origin[var] = origin

    def visit_If(self, node: ast.If) -> None:
        self.visit(node.test)                    # `if (x := make_b()):` always runs
        self.branch_depth += 1
        for child in node.body + node.orelse:
            self.visit(child)
        self.branch_depth -= 1

    def visit_Match(self, node: ast.AST) -> None:
        self.visit(node.subject)
        self.branch_depth += 1
        for case in node.cases:
            self.visit(case)
        self.branch_depth -= 1

    def _untype(self, name: str | None) -> None:
        """A binding that certainly happens before the code that follows it
        (`except E as x:` body, `case Point(x=v):`): forget the type outright."""
        if name:
            self.var_types.pop(name, None)
            self.var_origin.pop(name, None)

    def visit_MatchAs(self, node: ast.AST) -> None:
        self._untype(node.name)
        self.generic_visit(node)

    def visit_MatchStar(self, node: ast.AST) -> None:
        self._untype(node.name)

    def visit_MatchMapping(self, node: ast.AST) -> None:
        self._untype(node.rest)
        self.generic_visit(node)

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        self._untype(node.name)
        self.generic_visit(node)

    def _loop_assigned(self, body: list) -> dict[str, list]:
        """Names a loop body (re)binds: {name: [class or None, ...]}."""
        got: dict[str, list] = {}
        for st in body:
            for n in ast.walk(st):
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef,
                                  ast.Lambda)):
                    continue
                if isinstance(n, ast.Assign) and len(n.targets) == 1 \
                        and isinstance(n.targets[0], ast.Name) and isinstance(n.value, ast.Call):
                    cn = _base_name(n.value.func)
                    leaf = (cn or "").split(".")[-1]
                    got.setdefault(n.targets[0].id, []).append(
                        leaf if leaf[:1].isupper() else None)
                elif isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
                    got.setdefault(n.id, [])
        return got

    def _visit_loop(self, node: ast.AST) -> None:
        """A loop body may run 0, 1 or many times: a later iteration sees what
        an earlier one assigned (`x.f(); x = B()` -> x.f() may be A.f or B.f)."""
        if isinstance(node, (ast.For, ast.AsyncFor)):
            self.visit(node.iter)
        else:
            self.visit(node.test)
        self.branch_depth += 1
        for name, classes in self._loop_assigned(node.body).items():
            if name in self.var_types:
                for c in classes or [None]:
                    origin = self.var_origin.get(name) if c is None else None
                    self._type_var(name, c, origin)
        if isinstance(node, (ast.For, ast.AsyncFor)):
            saved, self.branch_depth = self.branch_depth, 0
            self.visit(node.target)              # `for x in items:` x is the item
            self.branch_depth = saved
        for child in node.body + node.orelse:
            self.visit(child)
        self.branch_depth -= 1

    visit_For = _visit_loop
    visit_AsyncFor = _visit_loop
    visit_While = _visit_loop

    def _shadowed(self, name: str) -> bool:
        return any(name in b for b in self.bound_stack)

    def _visit_scope(self, node: ast.AST) -> None:
        # bound_stack and nested_stack are parallel: push/pop BOTH (a call to a
        # comprehension variable `[cb() for cb in xs]` indexes nested_stack)
        self.bound_stack.append(_bindings(node))
        self.nested_stack.append(set())
        saved = dict(self.var_types), dict(self.var_origin)
        try:
            self.generic_visit(node)
        finally:
            self.var_types, self.var_origin = saved   # comprehension vars stay inside
            self.nested_stack.pop()
            self.bound_stack.pop()

    visit_Lambda = _visit_scope
    visit_ListComp = _visit_scope
    visit_SetComp = _visit_scope
    visit_DictComp = _visit_scope
    visit_GeneratorExp = _visit_scope

    def visit_Name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, ast.Store) and id(node) not in self.typed_targets:
            # ANY other rebinding forgets the type: `x = make()`, `for x in`,
            # `with .. as x`, `x, n = pair()`, `(x := f())`, `x += 1`
            self._type_var(node.id, None, None)
        if (isinstance(node.ctx, ast.Load) and id(node) not in self.call_funcs
                and not self._shadowed(node.id)):
            name = node.id
            caller = self._scope_key()
            if name in self.sym_import:
                mod, sym, level = self.sym_import[name]
                self.ex.raw_calls.append(RawCall(caller, sym, module=("." * level) + mod,
                                                 file=self.rel, line=node.lineno, ref=True))
            elif name in self.local_funcs and caller != node_key(self.rel, name):
                self.ex.raw_calls.append(RawCall(caller, name, file=self.rel,
                                                 line=node.lineno, ref=True))

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if (isinstance(node.ctx, ast.Load) and id(node) not in self.call_funcs
                and isinstance(node.value, ast.Name) and node.value.id == "self"
                and self.class_stack):
            self.ex.raw_calls.append(RawCall(self._scope_key(), node.attr,
                                             cls=self.class_stack[-1], file=self.rel,
                                             line=node.lineno, ref=True))
        self.generic_visit(node)

    def _shadow_scope(self, name: str) -> int | None:
        """Index of the innermost function scope that binds `name` locally."""
        for i in range(len(self.bound_stack) - 1, -1, -1):
            if name in self.bound_stack[i]:
                return i
        return None

    def visit_Call(self, node: ast.Call) -> None:
        caller = self._scope_key()
        before = len(self.ex.raw_calls)
        fn = node.func
        self.call_funcs.add(id(fn))
        line = node.lineno

        def add(name, **kw):
            self.ex.raw_calls.append(RawCall(caller, name, file=self.rel, line=line, **kw))

        if isinstance(fn, ast.Name):
            name = fn.id
            scope = self._shadow_scope(name)
            if name == "cls" and self.class_stack and scope is not None:
                add("__init__", cls=self.class_stack[-1])   # `cls(...)` in a classmethod
            elif scope is not None:
                # a local binding wins over the module-level function: a nested
                # def is a known target; a parameter / local variable is dynamic
                if name in self.nested_stack[scope]:
                    add(".".join([*self.class_stack, *self.func_stack[:scope + 1], name]))
            elif name in self.local_alts or (
                    name in self.sym_alts and not any(name in m for m in self.sym_import.maps[:-1])):
                # alternatives from this function's branches first, else the module's
                alts = self.local_alts[name] if name in self.local_alts else self.sym_alts[name]
                for mod, sym, level in alts:
                    if mod == "<local>":
                        add(self._def_name(sym, level), ambiguous=True)   # a local `def`
                    else:
                        add(sym, module=("." * level) + mod, ambiguous=True)
            elif name in self.sym_import:
                mod, sym, level = self.sym_import[name]
                add(sym, module=("." * level) + mod)
                if sym[:1].isupper():             # `Foo()` runs Foo.__init__
                    add("__init__", cls=sym, cls_module=("." * level) + mod)
            elif name in self.mod_alias:
                pass  # calling a module object; not a symbol call
            elif name in self.local_defs or not hasattr(builtins, name):
                add(self.local_redirect.get(name, name))   # local, or a global the linker may know
                if name in self.local_classes:
                    add("__init__", cls=name)
            # else: a builtin (format, sorted, ...) never resolves to repo code
        elif isinstance(fn, ast.Attribute):
            attr = fn.attr
            recv = fn.value
            if (isinstance(recv, ast.Call) and isinstance(recv.func, ast.Name)
                    and recv.func.id == "super" and self.class_stack):
                add(attr, cls=f"super:{self.class_stack[-1]}")
            elif isinstance(recv, ast.Name):
                rid = recv.id
                if rid in ("self", "cls") and self.class_stack:
                    add(attr, cls=f"self:{self.class_stack[-1]}")   # may run an override
                elif rid in self.var_types:
                    choices = self.var_types[rid]
                    if isinstance(choices, list):     # bound differently in branches
                        for cls_name, origin in choices:
                            if cls_name != "?":
                                add(attr, cls=cls_name, cls_module=origin, ambiguous=True)
                    else:
                        add(attr, cls=choices, cls_module=self.var_origin.get(rid))
                elif self._shadow_scope(rid) is not None:
                    pass                          # untyped local / parameter: dynamic
                elif rid in self.sym_import and self.sym_import[rid][1][:1].isupper():
                    mod, sym, level = self.sym_import[rid]   # ImportedClass.method(
                    add(attr, cls=sym, cls_module=("." * level) + mod)
                elif rid in self.mod_alias or rid in self.sym_import:
                    add(attr, module=self._module_of(f"{rid}.{attr}"))
                elif rid in self.local_classes:
                    add(attr, cls=rid)            # LocalClass.static()
            elif isinstance(recv, ast.Call) and isinstance(recv.func, (ast.Name, ast.Attribute)):
                # `K().run()`: the instance was just built — exactly class K
                cn = _base_name(recv.func) or ""
                leaf = cn.split(".")[-1]
                if cn in self.local_classes and self._shadow_scope(cn) is None:
                    add(attr, cls=cn)
                elif leaf[:1].isupper() and ("." in cn or cn in self.sym_import):
                    add(attr, cls=leaf, cls_module=self._module_of(cn))
            elif isinstance(recv, ast.Attribute):
                dotted = _base_name(fn)
                if dotted:
                    mod = self._module_of(dotted)
                    if mod:
                        add(attr, module=mod)
        if self.guard_depth:
            for rc in self.ex.raw_calls[before:]:
                rc.guarded = True
        self.generic_visit(node)

def _nested_defs(body: list) -> set[str]:
    """Names of defs/classes made directly in a function body, including inside
    its loops / ifs / with / try blocks (`for ..: def take(): ...`) — but not
    inside nested functions or classes, which are their own scopes."""
    out: set[str] = set()
    todo = list(body)
    while todo:
        st = todo.pop()
        if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out.add(st.name)
            continue
        for field in ("body", "orelse", "finalbody", "handlers", "cases"):
            todo.extend(x for x in getattr(st, field, []) or [] if isinstance(x, ast.AST))
    return out


def _final_bindings(body: list, inherited: dict | None = None) -> dict[str, list]:
    """name -> possible bindings after running `body`: (module, symbol, level)
    for an import, ("<local>", name, 0) for a def/class."""
    state: dict[str, list] = dict(inherited or {})

    def bind_stmt(st, st_state):
        if isinstance(st, ast.ImportFrom):
            for a in st.names:
                if a.name != "*":
                    st_state[a.asname or a.name] = [(st.module or "", a.name, st.level)]
        elif isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            st_state[st.name] = [("<local>", st.name, st.lineno)]
        elif isinstance(st, ast.If):
            branch(st_state, [st.body, st.orelse])
        elif isinstance(st, ast.Try) or type(st).__name__ == "TryStar":
            branch(st_state, [st.body] + [h.body for h in st.handlers])
            for sub in list(st.orelse) + list(st.finalbody):
                bind_stmt(sub, st_state)

    def branch(st_state, bodies):
        outs = []
        for b in bodies:
            bs = {k: list(v) for k, v in st_state.items()}
            for sub in b:
                bind_stmt(sub, bs)
            outs.append(bs)
        for name in {k for o in outs for k in o}:
            merged: list = []
            for o in outs:
                for alt in o.get(name, st_state.get(name, [])):
                    if alt not in merged:
                        merged.append(alt)
            st_state[name] = merged

    for st in body:
        bind_stmt(st, state)
    return state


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
    # pre-pass: a callback may be referenced above the `def` that defines it
    for top in tree.body:
        if isinstance(top, (ast.FunctionDef, ast.AsyncFunctionDef)):
            v.local_funcs.add(top.name)
            v.local_defs.add(top.name)
        elif isinstance(top, ast.ClassDef):
            v.local_defs.add(top.name)
            v.local_classes.add(top.name)
    # module-level names resolve to their FINAL binding (functions run after
    # the module body): a later `def` shadows an import, a later import rebinds
    # it, and names bound differently in if/else or try/except branches are
    # alternatives (`try: from fast import f / except: def f(): ...`)
    def module_defs(stmts):
        for st in stmts:
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                v.first_def.setdefault(st.name, st.lineno)
            for part in ("body", "orelse", "finalbody", "handlers"):
                if not isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    module_defs([x for x in getattr(st, part, []) if isinstance(x, ast.AST)])
            if isinstance(st, ast.ExceptHandler):
                module_defs(st.body)
    module_defs(tree.body)
    for name, alts in _final_bindings(tree.body).items():
        imports = [a for a in alts if a[0] != "<local>"]
        if len(alts) == 1 and not imports:
            # `def f` redefined later in the module: calls run the LAST one
            v.local_redirect[name] = v._def_name(name, alts[0][2])
        if len(alts) == 1 and imports:
            v.sym_import.maps[-1][name] = imports[0]
        elif len(alts) > 1:
            v.sym_alts[name] = alts
            if imports:
                v.sym_import.maps[-1][name] = imports[-1]
        else:
            v.sym_import.maps[-1].pop(name, None)       # a local def wins
    for top in tree.body:
        for n in ([top] if not isinstance(top, (ast.Try, ast.If)) else ast.walk(top)):
            if isinstance(n, ast.Import):
                for a in n.names:
                    alias = a.asname or a.name.split(".")[0]
                    v.mod_alias.maps[-1].setdefault(
                        alias, a.name if a.asname else a.name.split(".")[0])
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
