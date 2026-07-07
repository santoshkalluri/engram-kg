"""Regex extractors for non-Python code. Honest fallbacks: definitions,
imports, and call *candidates*; everything cross-file is deferred to the
linker. If the optional tree-sitter backend is installed it takes precedence
(see treesitter.py); these patterns are the zero-dependency floor.
"""

from __future__ import annotations

import re

from ..ids import node_key
from ..store import EdgeRec, NodeRec
from .base import Extraction, RawCall, RawImport, make_chunks

_IDENT = r"[A-Za-z_][A-Za-z0-9_]*"

# per-language: list of (kind, regex-with-name-group)
_DEF_PATTERNS: dict[str, list[tuple[str, re.Pattern]]] = {
    "javascript": [
        ("class", re.compile(rf"^\s*(?:export\s+)?(?:default\s+)?class\s+({_IDENT})")),
        ("function", re.compile(rf"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?function\s*\*?\s*({_IDENT})")),
        ("function", re.compile(rf"^\s*(?:export\s+)?(?:const|let|var)\s+({_IDENT})\s*=\s*(?:async\s*)?(?:\([^)]*\)|{_IDENT})\s*=>")),
        ("function", re.compile(rf"^\s*(?:export\s+)?(?:const|let|var)\s+({_IDENT})\s*=\s*(?:async\s+)?function")),
    ],
    "go": [
        ("function", re.compile(rf"^func\s+(?:\([^)]*\)\s+)?({_IDENT})\s*\(")),
        ("class", re.compile(rf"^type\s+({_IDENT})\s+(?:struct|interface)\b")),
    ],
    "rust": [
        ("function", re.compile(rf"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(?:unsafe\s+)?fn\s+({_IDENT})")),
        ("class", re.compile(rf"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:struct|enum|trait)\s+({_IDENT})")),
        ("class", re.compile(rf"^\s*impl(?:<[^>]*>)?\s+(?:{_IDENT}\s+for\s+)?({_IDENT})")),
    ],
    "java": [
        ("class", re.compile(rf"^\s*(?:public|private|protected)?\s*(?:static\s+)?(?:final\s+)?(?:abstract\s+)?(?:class|interface|enum|record)\s+({_IDENT})")),
        ("method", re.compile(rf"^\s*(?:public|private|protected)\s+(?:static\s+)?(?:final\s+)?(?:[\w<>\[\],.\s]+?)\s+({_IDENT})\s*\(")),
    ],
    "c": [
        ("function", re.compile(rf"^(?:static\s+|inline\s+|extern\s+)*[\w*]+[\s*]+({_IDENT})\s*\([^;]*$")),
        ("class", re.compile(rf"^\s*(?:typedef\s+)?struct\s+({_IDENT})")),
    ],
    "ruby": [
        ("class", re.compile(rf"^\s*(?:class|module)\s+({_IDENT})")),
        ("method", re.compile(rf"^\s*def\s+(?:self\.)?({_IDENT}[?!=]?)")),
    ],
    "php": [
        ("class", re.compile(rf"^\s*(?:abstract\s+|final\s+)?(?:class|interface|trait)\s+({_IDENT})")),
        ("function", re.compile(rf"^\s*(?:public|private|protected)?\s*(?:static\s+)?function\s+({_IDENT})")),
    ],
    "csharp": [
        ("class", re.compile(rf"^\s*(?:public|private|protected|internal)?\s*(?:static\s+|sealed\s+|abstract\s+|partial\s+)*(?:class|interface|struct|record|enum)\s+({_IDENT})")),
        ("method", re.compile(rf"^\s*(?:public|private|protected|internal)\s+(?:static\s+|async\s+|virtual\s+|override\s+|sealed\s+)*[\w<>\[\],.\s?]+?\s+({_IDENT})\s*\(")),
    ],
    "kotlin": [
        ("class", re.compile(rf"^\s*(?:open\s+|data\s+|sealed\s+|abstract\s+)*(?:class|interface|object)\s+({_IDENT})")),
        ("function", re.compile(rf"^\s*(?:override\s+|open\s+|private\s+|public\s+|internal\s+|suspend\s+)*fun\s+(?:<[^>]*>\s+)?({_IDENT})")),
    ],
    "swift": [
        ("class", re.compile(rf"^\s*(?:public\s+|open\s+|final\s+)*(?:class|struct|enum|protocol|extension)\s+({_IDENT})")),
        ("function", re.compile(rf"^\s*(?:public\s+|private\s+|internal\s+|open\s+|static\s+|override\s+)*func\s+({_IDENT})")),
    ],
    "scala": [
        ("class", re.compile(rf"^\s*(?:case\s+)?(?:class|object|trait)\s+({_IDENT})")),
        ("function", re.compile(rf"^\s*(?:override\s+|private\s+|protected\s+)*def\s+({_IDENT})")),
    ],
    "lua": [
        ("function", re.compile(rf"^\s*(?:local\s+)?function\s+({_IDENT}(?:[.:]{_IDENT})*)")),
    ],
    "bash": [
        ("function", re.compile(rf"^\s*(?:function\s+)?({_IDENT})\s*\(\)\s*\{{?")),
    ],
}
_DEF_PATTERNS["typescript"] = _DEF_PATTERNS["javascript"] + [
    ("class", re.compile(rf"^\s*(?:export\s+)?interface\s+({_IDENT})")),
    ("class", re.compile(rf"^\s*(?:export\s+)?type\s+({_IDENT})\s*=")),
    ("class", re.compile(rf"^\s*(?:export\s+)?enum\s+({_IDENT})")),
]
_DEF_PATTERNS["cpp"] = _DEF_PATTERNS["c"] + [
    ("class", re.compile(rf"^\s*(?:template\s*<[^>]*>\s*)?class\s+({_IDENT})")),
    ("method", re.compile(rf"^[\w:<>~&*\s]+?({_IDENT})::({_IDENT})\s*\(")),
]

_IMPORT_PATTERNS: dict[str, re.Pattern] = {
    "javascript": re.compile(r"""(?:import\s+(?:.+?\s+from\s+)?|require\s*\(\s*)['"]([^'"]+)['"]"""),
    "go": re.compile(r'^\s*(?:import\s+)?(?:\w+\s+)?"([\w./-]+)"'),
    "rust": re.compile(rf"^\s*use\s+([\w:]+)"),
    "java": re.compile(rf"^\s*import\s+(?:static\s+)?([\w.]+)"),
    "c": re.compile(r'^\s*#\s*include\s*[<"]([^>"]+)[>"]'),
    "ruby": re.compile(r"""^\s*require(?:_relative)?\s+['"]([^'"]+)['"]"""),
    "php": re.compile(rf"^\s*use\s+([\w\\]+)"),
    "csharp": re.compile(rf"^\s*using\s+(?:static\s+)?([\w.]+)\s*;"),
    "kotlin": re.compile(rf"^\s*import\s+([\w.]+)"),
    "swift": re.compile(rf"^\s*import\s+([\w.]+)"),
    "scala": re.compile(rf"^\s*import\s+([\w.]+)"),
    "lua": re.compile(r"""require\s*\(?\s*['"]([\w./]+)['"]"""),
    "bash": re.compile(r"""^\s*(?:source|\.)\s+([\w./~$-]+)"""),
}
_IMPORT_PATTERNS["typescript"] = _IMPORT_PATTERNS["javascript"]
_IMPORT_PATTERNS["cpp"] = _IMPORT_PATTERNS["c"]

_CALL_RE = re.compile(rf"\b({_IDENT})\s*\(")
_NON_CALLS = {
    "if", "for", "while", "switch", "catch", "return", "function", "def",
    "sizeof", "typeof", "new", "delete", "throw", "assert", "print", "println",
    "printf", "sprintf", "fprintf", "len", "cap", "make", "append", "panic",
    "defer", "go", "await", "yield", "super", "require", "import", "include",
    "when", "match", "until", "unless", "elsif", "case", "raise", "puts",
}


def _find_block_end(lines: list[str], start: int, lang: str) -> int:
    """Best-effort end line for a definition starting at `start` (1-indexed)."""
    n = len(lines)
    if lang in ("ruby", "lua", "bash"):
        opener = lines[start - 1]
        indent = len(opener) - len(opener.lstrip())
        for i in range(start, min(start + 400, n)):
            line = lines[i]
            if line.strip() in ("end", "}") and (len(line) - len(line.lstrip())) <= indent:
                return i + 1
        return min(start + 40, n)
    depth = 0
    seen_open = False
    for i in range(start - 1, min(start + 600, n)):
        depth += lines[i].count("{") - lines[i].count("}")
        if "{" in lines[i]:
            seen_open = True
        if seen_open and depth <= 0:
            return i + 1
    return min(start + 40, n)


def extract(rel: str, text: str, lang: str) -> Extraction:
    ex = Extraction()
    lines = text.splitlines()
    fname = rel.rsplit("/", 1)[-1]
    file_key = node_key(rel)
    ex.nodes.append(NodeRec(file_key, fname, "module", rel, 1, len(lines)))

    imp_re = _IMPORT_PATTERNS.get(lang)
    if imp_re:
        for i, line in enumerate(lines, 1):
            m = imp_re.search(line)
            if m:
                ex.raw_imports.append(RawImport(rel, m.group(1), None, None, i))

    defs: list[tuple[str, str, int, int]] = []  # (kind, name, start, end)
    seen_at_line: set[int] = set()
    for kind, pat in _DEF_PATTERNS.get(lang, []):
        for i, line in enumerate(lines, 1):
            if i in seen_at_line:
                continue
            m = pat.match(line)
            if not m:
                continue
            name = m.group(m.lastindex or 1)
            if name in _NON_CALLS:
                continue
            end = _find_block_end(lines, i, lang)
            defs.append((kind, name, i, end))
            seen_at_line.add(i)

    seen_keys: set[str] = set()
    for kind, name, start, end in sorted(defs, key=lambda d: d[2]):
        key = node_key(rel, name)
        if key in seen_keys:
            key = node_key(rel, f"{name}@{start}")
        seen_keys.add(key)
        ex.nodes.append(NodeRec(key, name, kind, rel, start, end,
                                lines[start - 1].strip()[:160]))
        ex.edges.append(EdgeRec(file_key, key, "contains", "EXTRACTED", 1.0, 1.0, rel, start))
        ex.chunks.extend(make_chunks(key, rel, lines, start, end))
        # call candidates inside the body — resolved (or dropped) by the linker
        callees: set[str] = set()
        for j in range(start, min(end, len(lines))):
            for cm in _CALL_RE.finditer(lines[j]):
                cn = cm.group(1)
                if cn != name and cn not in _NON_CALLS and not cn.isupper():
                    if cn not in callees:
                        callees.add(cn)
                        ex.raw_calls.append(RawCall(key, cn, file=rel, line=j + 1))

    covered = [(s, e) for _k, _n, s, e in defs]
    if not covered:
        ex.chunks.extend(make_chunks(file_key, rel, lines, 1, len(lines)))
    return ex
