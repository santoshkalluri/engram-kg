"""The system boundary: where the codebase touches the outside world.

A codebase is not understood until its edges are mapped — which environment
variables it reads, which external packages it leans on (handled in the
linker), and where execution enters. All deterministic regex/AST heuristics
over already-extracted nodes; conservative, EXTRACTED-stamped (the read is
literally in the source).
"""

from __future__ import annotations

import json
import re

from .store import EdgeRec, NodeRec

_ENV_PATTERNS = (
    re.compile(r"""os\.environ(?:\.get)?\s*[\[(]\s*['"]([A-Za-z_][A-Za-z0-9_]{0,60})['"]"""),
    re.compile(r"""os\.getenv\s*\(\s*['"]([A-Za-z_][A-Za-z0-9_]{0,60})['"]"""),
    re.compile(r"""process\.env(?:\.([A-Za-z_][A-Za-z0-9_]{0,60})|\[['"]([A-Za-z_][A-Za-z0-9_]{0,60})['"]\])"""),
    re.compile(r"""ENV\s*(?:\.fetch\s*\(|\[)\s*['"]([A-Za-z_][A-Za-z0-9_]{0,60})['"]"""),
    re.compile(r"""env::var(?:_os)?\s*\(\s*"([A-Za-z_][A-Za-z0-9_]{0,60})\""""),
    re.compile(r"""\bgetenv\s*\(\s*"([A-Za-z_][A-Za-z0-9_]{0,60})\""""),
    re.compile(r"""os\.Getenv\s*\(\s*"([A-Za-z_][A-Za-z0-9_]{0,60})\""""),
)

_MAIN_GUARD_RE = re.compile(r"""^if\s+__name__\s*==\s*['"]__main__['"]""", re.MULTILINE)
_ROUTE_DEC_RE = re.compile(
    r"""^\s*@[\w.]*\.(?:route|get|post|put|delete|patch|websocket)\s*\(\s*['"]([^'"]+)['"]""")
_DEF_RE = re.compile(r"^\s*(?:async\s+)?def\s+|^\s*(?:export\s+)?(?:async\s+)?function\s+")
MAX_ENV_PER_FILE = 30
# languages where a function named `main` is where the program starts
_MAIN_LANGS = frozenset({"c", "cpp", "go", "rust", "java", "kotlin"})


def _owner_key(spans: list[tuple[int, int, str]], line: int, default: str) -> str:
    owner, best = default, 1 << 30
    for lo, hi, key in spans:
        if lo <= line <= hi and (hi - lo) <= best:
            best = hi - lo
            owner = key
    return owner


def scan_boundary(rel: str, text: str, lang: str,
                  nodes: list[NodeRec]) -> tuple[list[NodeRec], list[EdgeRec]]:
    """Env-var nodes/edges; also mutates node meta to mark entry points."""
    lines = text.splitlines()
    spans = [(n.line_start or 0, n.line_end or 0, n.key)
             for n in nodes if n.line_start and n.line_end and "::" in n.key]
    file_key = rel
    out_nodes: dict[str, NodeRec] = {}
    out_edges: list[EdgeRec] = []

    # -- environment variables -------------------------------------------------
    seen_env: set[tuple[str, str]] = set()
    for i, line in enumerate(lines, 1):
        if len(seen_env) >= MAX_ENV_PER_FILE:
            break
        for pat in _ENV_PATTERNS:
            for m in pat.finditer(line):
                name = next((g for g in m.groups() if g), None)
                if not name:
                    continue
                key = f"env::{name}"
                owner = _owner_key(spans, i, file_key)
                if (owner, key) in seen_env:
                    continue
                seen_env.add((owner, key))
                out_nodes[key] = NodeRec(key, name, "envvar", None, None, None,
                                         None, None, {"boundary": "environment"})
                out_edges.append(EdgeRec(owner, key, "reads_env", "EXTRACTED",
                                         1.0, 1.0, rel, i))

    # -- entry points -----------------------------------------------------------
    by_line = {n.line_start: n for n in nodes if n.line_start and "::" in n.key}
    if lang == "python" and _MAIN_GUARD_RE.search(text):
        for n in nodes:
            if n.key == file_key:
                n.meta.setdefault("entrypoint", "script (__main__ guard)")
    if lang in _MAIN_LANGS:
        for n in nodes:
            if (n.name == "main" and n.kind in ("function", "method")
                    and not (n.meta or {}).get("declaration")):
                n.meta = dict(n.meta or {})
                n.meta.setdefault("entrypoint", "program start (main)")
    for i, line in enumerate(lines, 1):
        m = _ROUTE_DEC_RE.match(line)
        if not m:
            continue
        # the decorated def within the next few lines owns the route
        for j in range(i + 1, min(i + 6, len(lines) + 1)):
            n = by_line.get(j)
            if n is not None and _DEF_RE.match(lines[j - 1]):
                n.meta.setdefault("entrypoint", f"http {m.group(1)}")
                break
    return list(out_nodes.values()), out_edges


def entrypoints(store) -> list[tuple[str, str]]:
    """(node key, entrypoint description) for every marked entry point."""
    out = []
    for r in store.conn.execute(
            "SELECT key, meta FROM nodes WHERE meta LIKE '%entrypoint%' ORDER BY key"):
        try:
            ep = json.loads(r["meta"]).get("entrypoint")
        except (json.JSONDecodeError, TypeError):
            ep = None
        if ep:
            out.append((r["key"], ep))
    return out
