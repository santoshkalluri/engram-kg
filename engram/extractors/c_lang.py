"""First-class C extractor.

This is intentionally conservative: declarations, definitions, includes,
macros, structs/enums/unions, obvious call expressions, and function-pointer
dispatch candidates. It does not attempt full C type analysis. Ambiguous
pointer dispatch is surfaced as AMBIGUOUS by the linker instead of hidden.
"""

from __future__ import annotations

import re

from ..ids import node_key
from ..store import EdgeRec, NodeRec
from .base import Extraction, RawCall, RawImport, RawLink, make_chunks

_IDENT = r"[A-Za-z_][A-Za-z0-9_]*"
_INCLUDE_RE = re.compile(r'^\s*#\s*include\s*[<"]([^>"]+)[>"]', re.MULTILINE)
_MACRO_RE = re.compile(rf"^\s*#\s*define\s+({_IDENT})(\s*\([^)]*\))?", re.MULTILINE)
_STRUCT_RE = re.compile(rf"^\s*(?:typedef\s+)?(struct|enum|union)\s+({_IDENT})\b", re.MULTILINE)
_FUNC_RE = re.compile(
    rf"^\s*((?:(?:static|extern|inline|const|volatile|unsigned|signed|long|short)\s+)*"
    rf"(?:struct\s+{_IDENT}\s+|enum\s+{_IDENT}\s+|union\s+{_IDENT}\s+|{_IDENT}[\w\s\*]*?))"
    rf"\s+({_IDENT})\s*\(([^;{{}}]*)\)\s*([;{{])",
    re.MULTILINE,
)
_CALL_RE = re.compile(rf"\b({_IDENT})\s*\(")
_PTR_CALL_RE = re.compile(rf"\b{_IDENT}\s*(?:\[[^\]]+\]|\->[A-Za-z_][A-Za-z0-9_]*)+\s*\(")
_ADDR_IN_BRACES_RE = re.compile(rf"\{{[^{{}};]*\b({_IDENT})\b[^{{}};]*\}}")
_ADDR_ASSIGN_RE = re.compile(rf"(?:&\s*({_IDENT})\b|=\s*({_IDENT})\s*;)")
_SKIP_CALLS = {
    "if", "for", "while", "switch", "return", "sizeof", "alignof", "case",
    "do", "else", "typedef", "struct", "enum", "union",
}


def _mask_comments_and_strings(text: str) -> str:
    out = list(text)
    i = 0
    n = len(out)
    while i < n:
        ch = out[i]
        nxt = out[i + 1] if i + 1 < n else ""
        if ch == "/" and nxt == "/":
            while i < n and out[i] != "\n":
                out[i] = " "
                i += 1
        elif ch == "/" and nxt == "*":
            while i + 1 < n and not (out[i] == "*" and out[i + 1] == "/"):
                if out[i] != "\n":
                    out[i] = " "
                i += 1
            for j in range(i, min(i + 2, n)):
                if out[j] != "\n":
                    out[j] = " "
            i += 2
        elif ch in ("'", '"'):
            quote = ch
            out[i] = " "
            i += 1
            esc = False
            while i < n:
                c = out[i]
                if c != "\n":
                    out[i] = " "
                if esc:
                    esc = False
                elif c == "\\":
                    esc = True
                elif c == quote:
                    i += 1
                    break
                i += 1
        else:
            i += 1
    return "".join(out)


def _line_starts(text: str) -> list[int]:
    starts = [0]
    for i, ch in enumerate(text):
        if ch == "\n":
            starts.append(i + 1)
    return starts


def _line_for(starts: list[int], pos: int) -> int:
    import bisect
    return bisect.bisect_right(starts, pos)


def _brace_end(masked: str, open_pos: int) -> int:
    depth = 0
    for i in range(open_pos, len(masked)):
        if masked[i] == "{":
            depth += 1
        elif masked[i] == "}":
            depth -= 1
            if depth == 0:
                return i
    return len(masked) - 1


def _arity(params: str) -> int:
    p = params.strip()
    if not p or p == "void":
        return 0
    return len([x for x in p.split(",") if x.strip()])


def _address_taken(masked: str) -> set[str]:
    out: set[str] = set()
    for m in _ADDR_IN_BRACES_RE.finditer(masked):
        name = m.group(1)
        if name not in _SKIP_CALLS:
            out.add(name)
    for m in _ADDR_ASSIGN_RE.finditer(masked):
        name = next((g for g in m.groups() if g), None)
        if name and name not in _SKIP_CALLS:
            out.add(name)
    return out


def extract(rel: str, text: str, lang: str = "c") -> Extraction:
    ex = Extraction()
    lines = text.splitlines()
    file_key = node_key(rel)
    ex.nodes.append(NodeRec(file_key, rel.rsplit("/", 1)[-1], "module",
                            rel, 1, len(lines)))
    ex.chunks.extend(make_chunks(file_key, rel, lines, 1, len(lines)))

    masked = _mask_comments_and_strings(text)
    starts = _line_starts(text)
    seen: set[str] = {file_key}

    for m in _INCLUDE_RE.finditer(text):
        ex.raw_imports.append(RawImport(rel, m.group(1), None, None,
                                        _line_for(starts, m.start())))

    for m in _MACRO_RE.finditer(masked):
        name = m.group(1)
        line = _line_for(starts, m.start())
        key = node_key(rel, name)
        seen.add(key)
        macro_kind = "function-like" if m.group(2) else "object-like"
        ex.nodes.append(NodeRec(key, name, "macro", rel, line, line,
                                lines[line - 1].strip()[:180], None,
                                {"macro": macro_kind}))
        ex.edges.append(EdgeRec(file_key, key, "contains", "EXTRACTED",
                                1.0, 1.0, rel, line))

    for m in _STRUCT_RE.finditer(masked):
        name = m.group(2)
        line = _line_for(starts, m.start())
        key = node_key(rel, name)
        if key in seen:
            continue
        seen.add(key)
        ex.nodes.append(NodeRec(key, name, m.group(1), rel, line, line,
                                lines[line - 1].strip()[:180], None,
                                {"c_kind": m.group(1)}))
        ex.edges.append(EdgeRec(file_key, key, "contains", "EXTRACTED",
                                1.0, 1.0, rel, line))

    address_taken = _address_taken(masked)
    function_spans: list[tuple[int, int]] = []
    for m in _FUNC_RE.finditer(masked):
        if any(lo < m.start() < hi for lo, hi in function_spans):
            continue
        if "(*" in m.group(0) or m.group(2) in _SKIP_CALLS:
            continue
        name = m.group(2)
        line = _line_for(starts, m.start())
        is_definition = m.group(4) == "{"
        end_pos = _brace_end(masked, m.end() - 1) if is_definition else m.end()
        end_line = _line_for(starts, end_pos)
        key = node_key(rel, name)
        if key in seen:
            key = node_key(rel, f"{name}@{line}")
        seen.add(key)
        meta = {
            "language": lang,
            "arity": _arity(m.group(3)),
            "definition": is_definition,
            "declaration": not is_definition,
            "return_type": " ".join(m.group(1).split()),
        }
        ex.nodes.append(NodeRec(key, name, "function", rel, line, end_line,
                                lines[line - 1].strip()[:180], None, meta))
        ex.edges.append(EdgeRec(file_key, key, "contains", "EXTRACTED",
                                1.0, 1.0, rel, line))
        ex.chunks.extend(make_chunks(key, rel, lines, line, end_line))
        if is_definition:
            function_spans.append((m.start(), end_pos))
            body = masked[m.end():end_pos]
            seen_calls: set[str] = set()
            for cm in _CALL_RE.finditer(body):
                callee = cm.group(1)
                if callee not in _SKIP_CALLS and callee != name and callee not in seen_calls:
                    seen_calls.add(callee)
                    ex.raw_calls.append(RawCall(key, callee, file=rel,
                                                line=_line_for(starts, m.end() + cm.start())))
            if _PTR_CALL_RE.search(body):
                for candidate in sorted(address_taken):
                    ex.raw_calls.append(RawCall(key, candidate, file=rel, line=line))

    # Address-taken facts are useful even when no indirect call happens in this
    # file: they let queries explain dispatch tables and callback registries.
    for name in sorted(address_taken):
        ex.raw_links.append(RawLink(file_key, name, "symbol", rel, 1))

    return ex
