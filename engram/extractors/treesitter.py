"""Optional tree-sitter backend via tree-sitter-language-pack (one wheel,
100+ grammars). Auto-detected: if the import fails, regexlang.py is the floor.

Works with both tree-sitter Python API generations: <=0.25 (attributes:
node.type, node.children, tree.root_node) and >=0.26 (methods: node.kind(),
node.child(i), tree.root_node()).
"""

from __future__ import annotations

from ..ids import node_key
from ..store import EdgeRec, NodeRec
from .base import Extraction, RawCall, RawImport, make_chunks

try:
    from tree_sitter_language_pack import get_parser
    AVAILABLE = True
except ImportError:
    AVAILABLE = False
    get_parser = None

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


def _callee_name(node, src: str) -> str | None:
    fn = _field(node, "function") or _field(node, "name") or _field(node, "method")
    if fn is None:
        ch = _children(node)
        fn = ch[0] if ch else None
    if fn is None:
        return None
    k = _kind(fn)
    if k in _NAME_TYPES:
        return _text(fn, src)
    if k in _MEMBER_TYPES:
        prop = (_field(fn, "property") or _field(fn, "field") or _field(fn, "name"))
        if prop is not None:
            return _text(prop, src)
    return None


def _import_spec(node, src: str) -> str | None:
    for child in _children(node):
        k = _kind(child)
        if k in _STRING_TYPES:
            return _text(child, src).strip("\"'<>` ")
        if k in ("scoped_identifier", "identifier", "dotted_name",
                 "qualified_identifier", "scoped_use_list", "use_wildcard"):
            return _text(child, src)
    return None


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

    def walk(node, scope_key: str, scope_name: str | None):
        for child in _children(node):
            k = _kind(child)
            new_scope_key, new_scope_name = scope_key, scope_name
            def_kind = _DEF_TYPES.get(k)
            if def_kind:
                name = _node_name(child, text)
                if name:
                    qual = (f"{scope_name}.{name}"
                            if scope_name and def_kind == "method" else name)
                    key = node_key(rel, qual)
                    if key in seen_keys:
                        key = node_key(rel, f"{qual}@{_start_line(child)}")
                    seen_keys.add(key)
                    start, end = _start_line(child), _end_line(child)
                    sig = lines[start - 1].strip()[:160] if start <= len(lines) else name
                    ex.nodes.append(NodeRec(key, name, def_kind, rel, start, end, sig))
                    ex.edges.append(EdgeRec(scope_key, key, "contains",
                                            "EXTRACTED", 1.0, 1.0, rel, start))
                    ex.chunks.extend(make_chunks(key, rel, lines, start, end))
                    new_scope_key = key
                    new_scope_name = name if def_kind == "class" else scope_name
            elif k in _CALL_TYPES:
                name = _callee_name(child, text)
                if name and len(name) >= 2:
                    ex.raw_calls.append(RawCall(scope_key, name, file=rel,
                                                line=_start_line(child)))
            elif k in _IMPORT_TYPES:
                spec = _import_spec(child, text)
                if spec:
                    ex.raw_imports.append(RawImport(rel, spec, None, None,
                                                    _start_line(child)))
            walk(child, new_scope_key, new_scope_name)

    walk(root, file_key, None)
    if len(ex.nodes) == 1:
        ex.chunks.extend(make_chunks(file_key, rel, lines, 1, len(lines)))
    return ex
