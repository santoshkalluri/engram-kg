"""Solidity extractor.

Solidity is security-critical enough that treating it as generic C-like code
loses the important edges: external functions are entry points, modifiers are
guards, events are emitted, state variables are read/written, and a handful of
language constructs are worth surfacing as first-class cautions.

This extractor is deterministic and dependency-free. If tree-sitter is
available, a later backend can replace the declaration finder; the entity model
here is the stable interface.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from ..ids import node_key
from ..store import ChunkRec, EdgeRec, NodeRec
from .base import Extraction, RawCall, RawImport, make_chunks

_IDENT = r"[A-Za-z_][A-Za-z0-9_]*"

_IMPORT_RE = re.compile(
    r"""import\s+(?:(?:\{[^;]*\}|\*\s+as\s+%s|%s)\s+from\s+)?['"]([^'"]+)['"]\s*;"""
    % (_IDENT, _IDENT)
)
_CONTRACT_RE = re.compile(
    rf"\b(contract|interface|library)\s+({_IDENT})"
    rf"(?:\s+is\s+([^{'{'};]+?))?\s*{{",
    re.MULTILINE,
)
_EVENT_RE = re.compile(rf"\bevent\s+({_IDENT})\s*\([^;]*\)\s*;", re.DOTALL)
_MODIFIER_RE = re.compile(rf"\bmodifier\s+({_IDENT})\s*\([^)]*\)\s*([^{'{'};]*)[{{;]", re.DOTALL)
_FUNCTION_RE = re.compile(rf"\bfunction\s+({_IDENT})\s*\([^)]*\)\s*([^{'{'};]*)[{{;]", re.DOTALL)
_CONSTRUCTOR_RE = re.compile(rf"\bconstructor\s*\([^)]*\)\s*([^{'{'};]*)[{{;]", re.DOTALL)
_FALLBACK_RE = re.compile(rf"\bfallback\s*\([^)]*\)\s*([^{'{'};]*)[{{;]", re.DOTALL)
_RECEIVE_RE = re.compile(rf"\breceive\s*\(\s*\)\s*([^{'{'};]*)[{{;]", re.DOTALL)
_EMIT_RE = re.compile(rf"\bemit\s+({_IDENT})\s*\(")

_VISIBILITY = {"external", "public", "internal", "private"}
_MUTABILITY = {"payable", "view", "pure"}
_MODIFIER_SKIP = _VISIBILITY | _MUTABILITY | {
    "returns", "return", "virtual", "override", "memory", "calldata", "storage",
}
_STATE_SKIP = {
    "event", "modifier", "function", "constructor", "fallback", "receive",
    "using", "struct", "enum", "mapping", "type", "error",
}
_CALL_SKIP = _MODIFIER_SKIP | _STATE_SKIP | {
    "if", "for", "while", "require", "assert", "revert", "emit", "new",
    "return", "unchecked", "assembly",
}
_CAUTION_PATTERNS = (
    ("DELEGATECALL", re.compile(r"\bdelegatecall\s*\(")),
    ("SELFDESTRUCT", re.compile(r"\bselfdestruct\s*\(")),
    ("TX_ORIGIN", re.compile(r"\btx\.origin\b")),
    ("LOW_LEVEL_CALL_VALUE", re.compile(r"\.call\s*\{\s*value\s*:")),
    ("UNCHECKED", re.compile(r"\bunchecked\s*\{")),
    ("ASSEMBLY", re.compile(r"\bassembly\s*\{")),
)


@dataclass
class _Span:
    name: str
    key: str
    start: int
    end: int


def _mask_comments_and_strings(text: str) -> str:
    out = list(text)
    i = 0
    n = len(out)
    while i < n:
        ch = out[i]
        nxt = out[i + 1] if i + 1 < n else ""
        if ch == "/" and nxt == "/":
            j = i
            while j < n and out[j] != "\n":
                if out[j] != "\n":
                    out[j] = " "
                j += 1
            i = j
        elif ch == "/" and nxt == "*":
            j = i
            while j + 1 < n and not (out[j] == "*" and out[j + 1] == "/"):
                if out[j] != "\n":
                    out[j] = " "
                j += 1
            for k in range(j, min(j + 2, n)):
                if out[k] != "\n":
                    out[k] = " "
            i = j + 2
        elif ch in ("'", '"'):
            quote = ch
            j = i + 1
            out[i] = " "
            esc = False
            while j < n:
                c = out[j]
                if c != "\n":
                    out[j] = " "
                if esc:
                    esc = False
                elif c == "\\":
                    esc = True
                elif c == quote:
                    j += 1
                    break
                j += 1
            i = j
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


def _attrs(text: str) -> tuple[str | None, str | None, list[str]]:
    toks = re.findall(_IDENT, text)
    visibility = next((t for t in toks if t in _VISIBILITY), None)
    mutability = next((t for t in toks if t in _MUTABILITY), None)
    modifiers: list[str] = []
    for t in toks:
        if t in _MODIFIER_SKIP:
            continue
        if t and t[0].isupper():
            continue
        modifiers.append(t)
    return visibility, mutability, modifiers


def _signature(lines: list[str], line: int, fallback: str) -> str:
    if 1 <= line <= len(lines):
        return lines[line - 1].strip()[:180]
    return fallback


def _body_line_ranges(masked: str, start: int, end: int) -> list[tuple[int, int]]:
    """Top-level statement spans inside a contract body."""
    out: list[tuple[int, int]] = []
    depth = 0
    lo = start
    i = start
    while i < end:
        ch = masked[i]
        if ch == "{":
            depth += 1
            if depth == 1:
                lo = _brace_end(masked, i) + 1
                i = lo
                continue
        elif ch == "}":
            depth = max(0, depth - 1)
        elif ch == ";" and depth == 0:
            out.append((lo, i + 1))
            lo = i + 1
        i += 1
    return out


def _state_decl(stmt: str) -> tuple[str, str] | None:
    stripped = stmt.strip()
    if not stripped or "(" in stripped:
        return None
    first = re.match(_IDENT, stripped)
    if not first or first.group(0) in _STATE_SKIP:
        return None
    m = re.search(rf"\b({_IDENT})\s*(?:=[^;]*)?;\s*$", stripped, re.DOTALL)
    if not m:
        return None
    name = m.group(1)
    if name in _STATE_SKIP:
        return None
    typ = stripped[:m.start(1)].strip()
    return typ, name


def _add_guard_nodes(ex: Extraction, contract: _Span, modifiers: list[str],
                     declared: set[str], rel: str, line: int) -> None:
    for mod in modifiers:
        key = node_key(rel, f"{contract.name}.{mod}")
        if mod not in declared:
            ex.nodes.append(NodeRec(
                key, mod, "modifier", rel, line, line, mod,
                None, {"unresolved": True, "source": "modifier_invocation"}))
            declared.add(mod)
        ex.edges.append(EdgeRec(
            contract.key, key, "contains", "EXTRACTED", 0.7, 0.7, rel, line))


def _function_like(ex: Extraction, rel: str, lines: list[str], masked: str,
                   text: str, starts: list[int], contract: _Span,
                   regex: re.Pattern, kind: str, name_override: str | None,
                   events: dict[str, str], state_vars: dict[str, str],
                   modifiers: set[str]) -> None:
    body_mask = masked[contract.start:contract.end]
    for m in regex.finditer(body_mask):
        abs_start = contract.start + m.start()
        name = name_override or m.group(1)
        attr_group = 1 if name_override else 2
        attr_text = m.group(attr_group) or ""
        start_line = _line_for(starts, abs_start)
        open_pos = masked.find("{", contract.start + m.end() - 1, contract.end)
        if open_pos == -1:
            end_line = start_line
            body = ""
        else:
            close_pos = _brace_end(masked, open_pos)
            end_line = _line_for(starts, close_pos)
            body = text[open_pos:close_pos + 1]

        qual = f"{contract.name}.{name}"
        key = node_key(rel, qual)
        visibility, mutability, guards = _attrs(attr_text)
        meta = {"contract": contract.name}
        if visibility:
            meta["visibility"] = visibility
        if mutability:
            meta["mutability"] = mutability
        if kind == "function" and visibility in ("external", "public"):
            meta["entrypoint"] = "external function"
        if kind in ("fallback", "receive"):
            meta["entrypoint"] = kind
        ex.nodes.append(NodeRec(
            key, name, kind, rel, start_line, end_line,
            _signature(lines, start_line, name), None, meta))
        ex.edges.append(EdgeRec(contract.key, key, "contains", "EXTRACTED",
                                1.0, 1.0, rel, start_line))
        ex.chunks.extend(make_chunks(key, rel, lines, start_line, end_line))

        for guard in guards:
            guard_key = node_key(rel, f"{contract.name}.{guard}")
            if guard not in modifiers:
                ex.nodes.append(NodeRec(
                    guard_key, guard, "modifier", rel, start_line, start_line, guard,
                    None, {"unresolved": True, "source": "modifier_invocation"}))
                modifiers.add(guard)
                ex.edges.append(EdgeRec(contract.key, guard_key, "contains",
                                        "EXTRACTED", 0.7, 0.7, rel, start_line))
            ex.edges.append(EdgeRec(key, guard_key, "guarded_by", "EXTRACTED",
                                    1.0, 1.0, rel, start_line))

        for ev in set(_EMIT_RE.findall(body)):
            if ev in events:
                ex.edges.append(EdgeRec(key, events[ev], "emits", "EXTRACTED",
                                        1.0, 1.0, rel, start_line))

        for var, vkey in state_vars.items():
            if re.search(rf"\b{re.escape(var)}\s*(?:[+*/-]?=|\+\+|--)", body):
                ex.edges.append(EdgeRec(key, vkey, "writes", "EXTRACTED",
                                        1.0, 1.0, rel, start_line))
            elif re.search(rf"\b{re.escape(var)}\b", body):
                ex.edges.append(EdgeRec(key, vkey, "reads", "EXTRACTED",
                                        0.8, 0.8, rel, start_line))

        for label, pat in _CAUTION_PATTERNS:
            for cm in pat.finditer(body):
                line = _line_for(starts, open_pos + cm.start()) if open_pos >= 0 else start_line
                snippet = lines[line - 1].strip()[:160] if 1 <= line <= len(lines) else label
                ex.chunks.append(ChunkRec(
                    key, rel, line, line,
                    f"CAUTION({label}) {rel}:{line}: {snippet}", kind="caution"))

        for call in re.findall(rf"\b({_IDENT})\s*\(", body):
            if call not in _CALL_SKIP and call not in events and call != name:
                ex.raw_calls.append(RawCall(key, call, file=rel, line=start_line))


def extract(rel: str, text: str) -> Extraction:
    ex = Extraction()
    lines = text.splitlines()
    file_key = node_key(rel)
    ex.nodes.append(NodeRec(file_key, rel.rsplit("/", 1)[-1], "module",
                            rel, 1, len(lines)))
    ex.chunks.extend(make_chunks(file_key, rel, lines, 1, len(lines)))

    masked = _mask_comments_and_strings(text)
    starts = _line_starts(text)

    for m in _IMPORT_RE.finditer(text):
        ex.raw_imports.append(RawImport(rel, m.group(1), None, None,
                                        _line_for(starts, m.start())))

    contracts: list[_Span] = []
    for m in _CONTRACT_RE.finditer(masked):
        open_pos = masked.find("{", m.end() - 1)
        end = _brace_end(masked, open_pos)
        kind, name = m.group(1), m.group(2)
        start_line, end_line = _line_for(starts, m.start()), _line_for(starts, end)
        key = node_key(rel, name)
        contracts.append(_Span(name, key, open_pos + 1, end))
        ex.nodes.append(NodeRec(
            key, name, kind, rel, start_line, end_line,
            _signature(lines, start_line, name), None, {"solidity_kind": kind}))
        ex.edges.append(EdgeRec(file_key, key, "contains", "EXTRACTED",
                                1.0, 1.0, rel, start_line))
        ex.chunks.extend(make_chunks(key, rel, lines, start_line, end_line))
        bases = m.group(3) or ""
        for base in re.findall(_IDENT, bases):
            ex.raw_calls.append(RawCall(key, base, cls="__inherits__",
                                        file=rel, line=start_line))

    for c in contracts:
        body = masked[c.start:c.end]
        events: dict[str, str] = {}
        state_vars: dict[str, str] = {}
        modifiers: set[str] = set()

        for m in _EVENT_RE.finditer(body):
            name = m.group(1)
            line = _line_for(starts, c.start + m.start())
            key = node_key(rel, f"{c.name}.{name}")
            events[name] = key
            ex.nodes.append(NodeRec(key, name, "event", rel, line, line,
                                    _signature(lines, line, name), None,
                                    {"contract": c.name}))
            ex.edges.append(EdgeRec(c.key, key, "contains", "EXTRACTED",
                                    1.0, 1.0, rel, line))

        for lo, hi in _body_line_ranges(masked, c.start, c.end):
            decl = _state_decl(text[lo:hi])
            if not decl:
                continue
            typ, name = decl
            line = _line_for(starts, lo)
            key = node_key(rel, f"{c.name}.{name}")
            state_vars[name] = key
            ex.nodes.append(NodeRec(key, name, "state_var", rel, line, line,
                                    _signature(lines, line, name), None,
                                    {"contract": c.name, "type": typ}))
            ex.edges.append(EdgeRec(c.key, key, "contains", "EXTRACTED",
                                    1.0, 1.0, rel, line))

        for m in _MODIFIER_RE.finditer(body):
            name = m.group(1)
            line = _line_for(starts, c.start + m.start())
            key = node_key(rel, f"{c.name}.{name}")
            modifiers.add(name)
            ex.nodes.append(NodeRec(key, name, "modifier", rel, line,
                                    _line_for(starts, _brace_end(masked, c.start + m.end() - 1)),
                                    _signature(lines, line, name), None,
                                    {"contract": c.name}))
            ex.edges.append(EdgeRec(c.key, key, "contains", "EXTRACTED",
                                    1.0, 1.0, rel, line))
            ex.chunks.extend(make_chunks(key, rel, lines, line, line))

        _function_like(ex, rel, lines, masked, text, starts, c, _FUNCTION_RE,
                       "function", None, events, state_vars, modifiers)
        _function_like(ex, rel, lines, masked, text, starts, c, _CONSTRUCTOR_RE,
                       "constructor", "constructor", events, state_vars, modifiers)
        _function_like(ex, rel, lines, masked, text, starts, c, _FALLBACK_RE,
                       "fallback", "fallback", events, state_vars, modifiers)
        _function_like(ex, rel, lines, masked, text, starts, c, _RECEIVE_RE,
                       "receive", "receive", events, state_vars, modifiers)

    return ex
