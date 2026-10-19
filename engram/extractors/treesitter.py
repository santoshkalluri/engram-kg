"""Optional tree-sitter backend via tree-sitter-language-pack (one wheel,
100+ grammars). Auto-detected: if the import fails, regexlang.py is the floor.

Works with both tree-sitter Python API generations: <=0.25 (attributes:
node.type, node.children, tree.root_node) and >=0.26 (methods: node.kind(),
node.child(i), tree.root_node()).
"""

from __future__ import annotations

import hashlib

from ..ids import node_key
from ..store import EdgeRec, NodeRec
from .base import Extraction, RawCall, RawImport, make_chunks

try:
    from tree_sitter_language_pack import get_parser
    AVAILABLE = True
except ImportError:
    AVAILABLE = False
    get_parser = None



def grammar_signature() -> str:
    """Short hash of the installed grammar packages: a grammar upgrade renames
    node types and changes what is extracted, so it belongs in the extractor
    fingerprint. "" when tree-sitter is not installed."""
    if not AVAILABLE:
        return ""
    try:
        from importlib.metadata import PackageNotFoundError, version
    except ImportError:
        return ""
    parts = []
    for pkg in ("tree-sitter-language-pack", "tree-sitter"):
        try:
            parts.append(f"{pkg}={version(pkg)}")
        except (PackageNotFoundError, ValueError):
            parts.append(f"{pkg}=?")
    return hashlib.sha256("|".join(parts).encode()).hexdigest()[:12]


_LANGS = {
    "javascript": "javascript", "typescript": "typescript", "go": "go",
    "rust": "rust", "java": "java", "c": "c", "cpp": "cpp", "ruby": "ruby",
    "csharp": "csharp", "kotlin": "kotlin", "swift": "swift", "scala": "scala",
    "lua": "lua", "php": "php", "bash": "bash",
}

_DEF_TYPES: dict[str, str] = {
    "function_declaration": "function", "function_definition": "function",
    "method_declaration": "method", "method_definition": "method",
    "function_item": "function",
    "class_declaration": "class", "class_definition": "class",
    "class_specifier": "class",
    "struct_specifier": "class", "struct_item": "class",
    "enum_item": "class", "trait_item": "class", "impl_item": "class",
    "interface_declaration": "class", "enum_declaration": "class",
    "type_declaration": "class",
    "class": "class", "module": "class", "method": "method",
    "singleton_method": "method",
    "generator_function_declaration": "function",
    "constructor_declaration": "method",
    "record_declaration": "class",
    "object_declaration": "class",
    "protocol_declaration": "class",
    "trait_declaration": "class",
}

_CALL_TYPES = {"call_expression", "call", "method_invocation", "macro_invocation",
               "new_expression", "object_creation_expression"}

_IMPORT_TYPES = {"import_statement", "import_declaration", "import_spec",
                 "use_declaration", "preproc_include", "import_header",
                 "using_directive"}

_NAME_TYPES = ("identifier", "type_identifier", "field_identifier", "constant",
               "property_identifier", "simple_identifier")

_MEMBER_TYPES = ("member_expression", "field_expression", "selector_expression",
                 "attribute", "scoped_identifier", "navigation_expression")

_STRING_TYPES = ("string", "string_literal", "interpreted_string_literal",
                 "system_lib_string", "raw_string_literal")


# -- API compat layer ---------------------------------------------------------
def _maybe_call(v):
    return v() if callable(v) else v


def _kind(n) -> str:
    return _maybe_call(getattr(n, "kind", None) or n.type)


def _children(n):
    ch = getattr(n, "children", None)
    if ch is not None and not callable(ch):
        return ch
    return [n.child(i) for i in range(_maybe_call(n.child_count))]


def _field(n, name: str):
    try:
        return n.child_by_field_name(name)
    except Exception:
        return None


def _row(pos) -> int:
    pos = _maybe_call(pos)
    return pos.row if hasattr(pos, "row") else pos[0]


def _start_line(n) -> int:
    return _row(getattr(n, "start_position", None) or n.start_point) + 1


def _end_line(n) -> int:
    return _row(getattr(n, "end_position", None) or n.end_point) + 1


def _text(n, src: str) -> str:
    raw = getattr(n, "text", None)
    if raw is not None and not callable(raw):
        return raw.decode("utf-8", "replace") if isinstance(raw, bytes) else str(raw)
    return src[_maybe_call(n.start_byte):_maybe_call(n.end_byte)]


def _parse(parser, text: str):
    try:
        return parser.parse(text)
    except TypeError:
        return parser.parse(text.encode("utf-8"))


def _root(tree):
    return _maybe_call(tree.root_node)


# -- extraction ----------------------------------------------------------------
def _node_name(node, src: str) -> str | None:
    n = _field(node, "name")
    if n is not None:
        return _text(n, src)
    for child in _children(node):
        if _kind(child) in _NAME_TYPES:
            return _text(child, src)
    return None


def _type_name(t, src: str) -> str | None:
    """Bare type name of a type node: `*Server` / `Server[T]` / `Foo<T>` /
    `a::Foo` -> the last plain type identifier before any type arguments."""
    if t is None:
        return None
    k = _kind(t)
    if k in ("type_identifier", "identifier", "simple_identifier"):
        return _text(t, src)
    inner = _field(t, "type") or _field(t, "name")
    if inner is not None and inner is not t:
        return _type_name(inner, src)
    for child in _children(t):
        if _kind(child) in ("type_identifier", "identifier"):
            return _text(child, src)
        if _kind(child) in ("pointer_type", "generic_type", "scoped_type_identifier",
                            "reference_type"):
            return _type_name(child, src)
    return None


def _go_receiver(node, src: str) -> tuple[str | None, str | None]:
    """`func (s *Server) Handle()` -> ("Server", "s")."""
    recv = _field(node, "receiver")
    if recv is None:
        return None, None
    for p in _children(recv):
        if _kind(p) == "parameter_declaration":
            var = _field(p, "name")
            return _type_name(_field(p, "type"), src), (_text(var, src) if var else None)
    return None, None


def _def_name(node, k: str, src: str) -> str | None:
    if k == "impl_item":
        # `impl Trait for Type`: the methods belong to Type, not to Trait
        return _type_name(_field(node, "type"), src) or _node_name(node, src)
    return _node_name(node, src)


def _member_parts(n, src: str):
    """(object node, member name) of a member/selector/field/scoped/navigation
    expression, or None when the grammar shape is not one we know."""
    if _kind(n) == "navigation_expression":       # Kotlin: no field names
        ch = _children(n)
        if len(ch) < 2:
            return None
        ids = [c for c in _children(ch[-1]) if _kind(c) in _NAME_TYPES]
        return (ch[0], _text(ids[-1], src)) if ids else None
    prop = _field(n, "property") or _field(n, "field") or _field(n, "name")
    if prop is None:
        return None
    obj = (_field(n, "object") or _field(n, "operand") or _field(n, "value")
           or _field(n, "path") or _field(n, "scope"))
    return obj, _text(prop, src)


def _receiver(obj, src: str):
    """Receiver of a member call -> (root kind, root text, middle names):
    `a.b.c()` has root `a` and middle ["b"]. None when the root is not a
    plain name or keyword (a call result, an index, a literal)."""
    middle: list[str] = []
    while obj is not None and _kind(obj) in _MEMBER_TYPES + ("field_access",):
        got = _member_parts(obj, src)
        if got is None:
            return None
        obj, nm = got
        middle.insert(0, nm)
    if obj is None:
        return None
    k = _kind(obj)
    if k in _NAME_TYPES or k in ("package_identifier", "this", "self", "super", "crate",
                                 "this_expression", "super_expression"):
        return k, _text(obj, src), middle
    return None


def _callee(node, src: str):
    """(callee name, receiver node or None, receiver-is-a-path) for a call
    node. The name is the callee's last identifier, as before; the receiver
    is kept so the caller can qualify the call."""
    k = _kind(node)
    if k == "method_invocation":                  # Java: object + name fields
        nm = _field(node, "name")
        return (_text(nm, src) if nm else None), _field(node, "object"), False
    if k in ("new_expression", "object_creation_expression"):
        # `new Session()` constructs the class: a call to the class node
        t = _field(node, "constructor") or _field(node, "type")
        if t is not None and _kind(t) in _MEMBER_TYPES:
            got = _member_parts(t, src)
            return (got[1], got[0], False) if got else (None, None, False)
        return _type_name(t, src), None, False
    fn = _field(node, "function") or _field(node, "name") or _field(node, "method")
    if fn is None:
        ch = _children(node)
        fn = ch[0] if ch else None
    if fn is None:
        return None, None, False
    fk = _kind(fn)
    if fk in _NAME_TYPES:
        return _text(fn, src), None, False
    if fk in _MEMBER_TYPES:
        got = _member_parts(fn, src)
        if got is not None:
            return got[1], got[0], fk == "scoped_identifier"
    return None, None, False


def _callee_name(node, src: str) -> str | None:
    return _callee(node, src)[0]


def _import_spec(node, src: str) -> str | None:
    for child in _children(node):
        k = _kind(child)
        if k in _STRING_TYPES:
            return _text(child, src).strip("\"'<>` ")
        if k in ("scoped_identifier", "identifier", "dotted_name",
                 "qualified_identifier", "scoped_use_list", "use_wildcard"):
            return _text(child, src)
    return None


# -- import tables ---------------------------------------------------------------
# alias -> (spec, symbol). symbol None: the alias names a whole module/package
# (`import * as ns`, Go `import "a/b/pkg"`); `alias.f()` is f IN spec.
# symbol set: the alias names one imported item (`import {login} from './auth'`,
# Rust `use crate::auth::login`, Java `import a.b.C`); `alias()` calls it and
# `alias.f()` is member f OF it.
_RECEIVER_LANGS = ("go", "javascript", "typescript", "rust", "java", "kotlin")


def _str_value(n, src: str) -> str:
    return _text(n, src).strip("\"'` ")


def _go_alias(path: str) -> str:
    """Default Go package name for an import path: the last element, minus a
    major-version element (`.../v2`) and the `go-`/`.vN` decorations that
    package names cannot carry. A package whose name differs from its
    directory is simply not bound (its calls stay bare names)."""
    parts = [p for p in path.split("/") if p]
    if len(parts) > 1 and parts[-1][:1] == "v" and parts[-1][1:].isdigit():
        parts.pop()
    last = parts[-1] if parts else path
    last = last.split(".v")[0] if ".v" in last else last
    if last.startswith("go-"):
        last = last[3:]
    return last.replace("-", "_")


def _rs_use(node, prefix: list[str], src: str, out: dict) -> None:
    """Bindings of a Rust `use` tree (nested lists, `as`, `self` in a list)."""
    k = _kind(node)
    if k in ("identifier", "crate", "super", "self") and not prefix:
        return                                     # `use foo;` binds nothing new
    if k == "identifier":
        segs = prefix + [_text(node, src)]
    elif k == "scoped_identifier":
        segs = prefix + _text(node, src).replace(" ", "").split("::")
    elif k == "self":                              # `use std::io::{self, Read}`
        if prefix:
            out[prefix[-1]] = ("::".join(prefix[:-1]), prefix[-1])
        return
    elif k == "use_as_clause":
        path, alias = _field(node, "path"), _field(node, "alias")
        if path is None or alias is None:
            return
        segs = prefix + _text(path, src).replace(" ", "").split("::")
        out[_text(alias, src)] = ("::".join(segs[:-1]), segs[-1])
        return
    elif k == "scoped_use_list":
        path, lst = _field(node, "path"), _field(node, "list")
        more = _text(path, src).replace(" ", "").split("::") if path is not None else []
        if lst is not None:
            for c in _children(lst):
                _rs_use(c, prefix + more, src, out)
        return
    elif k == "use_list":
        for c in _children(node):
            _rs_use(c, prefix, src, out)
        return
    else:
        return                                     # use_wildcard and unknown shapes
    if len(segs) >= 2:
        out[segs[-1]] = ("::".join(segs[:-1]), segs[-1])


def _js_require(node, src: str) -> str | None:
    """`require('./x')` -> './x'."""
    if node is None or _kind(node) != "call_expression":
        return None
    fn = _field(node, "function")
    if fn is None or _kind(fn) != "identifier" or _text(fn, src) != "require":
        return None
    args = _field(node, "arguments")
    for a in _children(args) if args is not None else ():
        if _kind(a) in _STRING_TYPES:
            return _str_value(a, src)
    return None


def _bindings(root, src: str, lang: str) -> dict[str, tuple[str, str | None]]:
    out: dict[str, tuple[str, str | None]] = {}

    def visit(n):
        k = _kind(n)
        if lang == "go" and k == "import_spec":
            path = _field(n, "path")
            if path is None:
                return
            spec = _str_value(path, src)
            name = _field(n, "name")
            if name is None:
                out[_go_alias(spec)] = (spec, None)
            elif _kind(name) == "package_identifier":
                out[_text(name, src)] = (spec, None)
            return                                 # `.` and `_` imports bind nothing
        if lang in ("javascript", "typescript"):
            if k == "import_statement":
                srcn = _field(n, "source")
                spec = _str_value(srcn, src) if srcn is not None else None
                for c in _children(n):
                    if _kind(c) == "import_require_clause":   # `import x = require('y')`
                        ids = [x for x in _children(c) if _kind(x) == "identifier"]
                        strs = [x for x in _children(c) if _kind(x) in _STRING_TYPES]
                        if ids and strs:
                            out[_text(ids[0], src)] = (_str_value(strs[0], src), None)
                    if _kind(c) != "import_clause" or spec is None:
                        continue
                    for part in _children(c):
                        pk = _kind(part)
                        if pk == "identifier":             # default import
                            out[_text(part, src)] = (spec, None)
                        elif pk == "namespace_import":
                            for x in _children(part):
                                if _kind(x) == "identifier":
                                    out[_text(x, src)] = (spec, None)
                        elif pk == "named_imports":
                            for sp in _children(part):
                                if _kind(sp) != "import_specifier":
                                    continue
                                nm, al = _field(sp, "name"), _field(sp, "alias")
                                if nm is not None:
                                    out[_text(al or nm, src)] = (spec, _text(nm, src))
                return
            if k == "variable_declarator":
                spec = _js_require(_field(n, "value"), src)
                name = _field(n, "name")
                if spec and name is not None:
                    if _kind(name) == "identifier":
                        out[_text(name, src)] = (spec, None)
                    elif _kind(name) == "object_pattern":   # const {a, b: c} = require()
                        for p in _children(name):
                            if _kind(p) == "shorthand_property_identifier_pattern":
                                out[_text(p, src)] = (spec, _text(p, src))
                            elif _kind(p) == "pair_pattern":
                                key, val = _field(p, "key"), _field(p, "value")
                                if key is not None and val is not None \
                                        and _kind(val) == "identifier":
                                    out[_text(val, src)] = (spec, _text(key, src))
        if lang == "rust" and k == "use_declaration":
            arg = _field(n, "argument")
            if arg is not None:
                _rs_use(arg, [], src, out)
            return
        if lang == "java" and k == "import_declaration":
            if any(_kind(c) == "asterisk" for c in _children(n)):
                return                             # `import a.b.*`: nothing named
            for c in _children(n):
                if _kind(c) == "scoped_identifier":
                    segs = _text(c, src).replace(" ", "").split(".")
                    out[segs[-1]] = (".".join(segs[:-1]), segs[-1])
            return
        if lang == "kotlin" and k == "import_header":
            path = next((c for c in _children(n) if _kind(c) == "identifier"), None)
            if path is None or _text(n, src).rstrip().endswith("*"):
                return
            segs = _text(path, src).replace(" ", "").split(".")
            alias = segs[-1]
            for c in _children(n):
                if _kind(c) == "import_alias":
                    ids = [x for x in _children(c) if _kind(x) in _NAME_TYPES]
                    alias = _text(ids[-1], src) if ids else alias
            if len(segs) >= 2:
                out[alias] = (".".join(segs[:-1]), segs[-1])
            return
        for c in _children(n):
            visit(c)

    visit(root)
    return out


def _js_reexport(node, src: str) -> RawImport | None:
    """`export * from './x'` / `export {a, b as c} from './x'`: a dependency
    edge plus the names it forwards, so the linker can follow barrel files."""
    srcn = _field(node, "source")
    if srcn is None:
        return None
    names: list[list[str]] = []
    star = False
    for c in _children(node):
        ck = _kind(c)
        if ck == "*":
            star = True
        elif ck == "namespace_export":             # `export * as ns from`: not followed
            return RawImport("", _str_value(srcn, src), None, None, _start_line(node))
        elif ck == "export_clause":
            for sp in _children(c):
                if _kind(sp) == "export_specifier":
                    nm, al = _field(sp, "name"), _field(sp, "alias")
                    if nm is not None:
                        names.append([_text(nm, src), _text(al or nm, src)])
    if star:
        names = [["*", "*"]]
    return RawImport("", _str_value(srcn, src), None, None, _start_line(node),
                     reexport=names or None)


_SELF_ROOTS = ("this", "self", "this_expression")
_FN_VALUES = ("arrow_function", "function_expression", "function",
              "generator_function")


def _qualify(lang: str, name: str, recv, path: bool, bindings: dict,
             self_cls: str | None, recv_vars: tuple) -> tuple[str, str | None, str | None]:
    """(name, module, cls) for one call, from its receiver and the file's
    import table. Anything not recognised stays a bare name (module and cls
    None) and the linker falls back to its name rules, exactly as before."""
    if recv is None:                               # bare call `f()`
        b = bindings.get(name)
        if b is not None and b[1] is not None:
            return b[1], b[0], None                # an imported item: f IN spec
        if lang in ("java", "kotlin") and self_cls:
            return name, None, self_cls            # implicit `this.`
        return name, None, None
    rk, root, middle = recv
    if lang == "rust" and path:                    # `a::b::f()`: a module/type path
        if rk in ("crate", "super", "self"):
            return name, "::".join([root] + middle), None
        if root == "Self" and not middle:
            return name, None, self_cls
        b = bindings.get(root)
        if b is not None:
            full = ([b[0]] if b[0] else []) + [b[1] or root] + middle
            return name, "::".join(full), None
        if root[:1].isupper():
            return (name, None, root) if not middle else (name, None, None)
        return name, "::".join([root] + middle), None   # child module / extern crate
    if middle:
        return name, None, None                    # `a.b.f()`: receiver type unknown
    if rk in _SELF_ROOTS:
        return name, None, self_cls
    if lang == "go":
        if root in recv_vars:
            return name, None, self_cls            # `s.run()` on the method receiver
        b = bindings.get(root)
        return (name, b[0], None) if b is not None else (name, None, None)
    b = bindings.get(root)
    if b is not None:
        return name, b[0], b[1]                    # `ns.f()` / `Imported.f()`
    if rk in _NAME_TYPES and root[:1].isupper() and lang != "rust":
        return name, None, root                    # `Cls.f()`: static / same-package class
    return name, None, None


def extract(rel: str, text: str, lang: str) -> Extraction | None:
    if not AVAILABLE or lang not in _LANGS:
        return None
    try:
        tree = _parse(get_parser(_LANGS[lang]), text)
        root = _root(tree)
    except Exception:
        return None

    ex = Extraction()
    lines = text.splitlines()
    fname = rel.rsplit("/", 1)[-1]
    file_key = node_key(rel)
    ex.nodes.append(NodeRec(file_key, fname, "module", rel, 1, len(lines)))
    seen_keys: set[str] = {file_key}
    receiver_aware = lang in _RECEIVER_LANGS
    try:
        bindings = _bindings(root, text, lang) if receiver_aware else {}
    except Exception:
        bindings = {}                               # unknown grammar shape: bare names

    def define(child, name: str, def_kind: str, qual: str) -> str:
        key = node_key(rel, qual)
        if key in seen_keys:
            key = node_key(rel, f"{qual}@{_start_line(child)}")
        seen_keys.add(key)
        start, end = _start_line(child), _end_line(child)
        sig = lines[start - 1].strip()[:160] if start <= len(lines) else name
        ex.nodes.append(NodeRec(key, name, def_kind, rel, start, end, sig))
        return key

    # ctx: (scope key, enclosing class name, `this`/`self` class, receiver
    # variable names (Go), directly inside a class body)
    def walk(node, ctx):
        scope_key, scope_name, self_cls, recv_vars, in_body = ctx
        for child in _children(node):
            k = _kind(child)
            new_ctx = ctx
            def_kind = _DEF_TYPES.get(k)
            if k == "type_spec" and lang == "go":
                def_kind = "class"                 # `type Server struct{...}`
            if (k == "variable_declarator" and lang in ("javascript", "typescript")
                    and scope_key == file_key and _field(child, "value") is not None
                    and _kind(_field(child, "value")) in _FN_VALUES):
                def_kind = "function"              # `export const login = () => ...`
            if def_kind:
                name = _def_name(child, k, text)
                if name:
                    qual = name
                    rcls, rvar = (None, None)
                    if k == "method_declaration" and lang == "go":
                        rcls, rvar = _go_receiver(child, text)
                        qual = f"{rcls}.{name}" if rcls else name
                    elif scope_name and (def_kind == "method" or (
                            in_body and def_kind == "function"
                            and lang in ("rust", "kotlin"))):
                        # Rust impl / Kotlin class functions keep kind
                        # "function" (bare-name fallback still sees them) but
                        # are keyed Cls.f so `self.f()` finds them
                        qual = f"{scope_name}.{name}"
                    key = define(child, name, def_kind, qual)
                    start, end = _start_line(child), _end_line(child)
                    ex.edges.append(EdgeRec(scope_key, key, "contains",
                                            "EXTRACTED", 1.0, 1.0, rel, start))
                    ex.chunks.extend(make_chunks(key, rel, lines, start, end))
                    if def_kind == "class":
                        new_ctx = (key, name, name, (), True)
                    elif rcls:
                        new_ctx = (key, scope_name, rcls, (rvar,) if rvar else (), False)
                    else:
                        new_ctx = (key, scope_name, self_cls, recv_vars, False)
            elif k in _CALL_TYPES:
                try:
                    name, recv_node, path = _callee(child, text)
                except Exception:
                    name, recv_node, path = None, None, False
                if name and len(name) >= 2:
                    module = cls = None
                    if receiver_aware:
                        try:
                            recv = _receiver(recv_node, text) if recv_node is not None else None
                            if recv_node is None or recv is not None:
                                name, module, cls = _qualify(lang, name, recv, path, bindings,
                                                             self_cls, recv_vars)
                        except Exception:
                            module = cls = None
                    ex.raw_calls.append(RawCall(scope_key, name, module=module, cls=cls,
                                                file=rel, line=_start_line(child),
                                                bare=receiver_aware and recv_node is None))
                if lang in ("javascript", "typescript") and k == "call_expression":
                    spec = _js_require(child, text)
                    if spec:
                        ex.raw_imports.append(RawImport(rel, spec, None, None,
                                                        _start_line(child)))
            elif k in _IMPORT_TYPES:
                spec = _import_spec(child, text)
                if spec:
                    ex.raw_imports.append(RawImport(rel, spec, None, None,
                                                    _start_line(child)))
            elif k == "export_statement" and lang in ("javascript", "typescript"):
                ri = _js_reexport(child, text)
                if ri is not None:
                    ri.file = rel
                    ex.raw_imports.append(ri)
            walk(child, new_ctx)

    walk(root, (file_key, None, None, (), False))
    if len(ex.nodes) == 1:
        ex.chunks.extend(make_chunks(file_key, rel, lines, 1, len(lines)))
    return ex
