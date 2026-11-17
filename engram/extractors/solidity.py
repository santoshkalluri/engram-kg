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
from dataclasses import dataclass, field

from ..ids import node_key
from ..store import ChunkRec, EdgeRec, NodeRec
from .base import Extraction, RawCall, RawImport, RawRef, make_chunks
from . import sol_state

_IDENT = r"[A-Za-z_][A-Za-z0-9_]*"

_IMPORT_RE = re.compile(
    r"""import\s+(?:(?:\{[^;]*\}|\*\s+as\s+%s|%s)\s+from\s+)?['"]([^'"]+)['"]"""
    r"""(?:\s+as\s+%s)?\s*;""" % (_IDENT, _IDENT, _IDENT)
)
_CONTRACT_RE = re.compile(
    rf"\b(contract|interface|library)\s+({_IDENT})"
    rf"(?:\s+is\s+([^{'{'};]+?))?\s*{{",
    re.MULTILINE,
)
_EVENT_RE = re.compile(rf"\bevent\s+({_IDENT})\s*\([^;]*\)\s*;", re.DOTALL)
_P0 = r"\([^()]*\)"
for _ in range(5):                                # balanced to 6 levels: nested mapping params
    _P0 = r"\((?:[^()]|" + _P0 + r")*\)"
_PARAMS = _P0
# `modifier lock { ... }`: the parameter list is optional
_MODIFIER_RE = re.compile(rf"\bmodifier\s+({_IDENT})\s*(?:{_PARAMS})?\s*([^{'{'};]*)[{{;]", re.DOTALL)
# pre-0.6 fallback: `function () external payable { ... }` (a body, no name)
_OLD_FALLBACK_RE = re.compile(rf"\bfunction\s*{_PARAMS}\s*([^{'{'};]*)\{{", re.DOTALL)
_FUNCTION_RE = re.compile(rf"\bfunction\s+({_IDENT})\s*{_PARAMS}\s*([^{'{'};]*)[{{;]", re.DOTALL)
_CONSTRUCTOR_RE = re.compile(rf"\bconstructor\s*{_PARAMS}\s*([^{'{'};]*)[{{;]", re.DOTALL)
_FALLBACK_RE = re.compile(rf"\bfallback\s*{_PARAMS}\s*([^{'{'};]*)[{{;]", re.DOTALL)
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
    types: dict[str, str] = field(default_factory=dict)       # var -> declared type
    using: dict[str, list[str]] = field(default_factory=dict) # type ("*" = any) -> libraries
    elem_types: dict[str, str] = field(default_factory=dict)  # mapping/array var -> value type
    returns: dict[str, str] = field(default_factory=dict)     # function -> first return type


_BARE_CALL_RE = re.compile(rf"(?<![.\w])({_IDENT})\s*\(")
_NEW_RE = re.compile(rf"\bnew\s+({_IDENT})\s*\(")
# `IERC20 public token;` `IVault vault_,` `IPool memory p =`
_VAR_DECL_RE = re.compile(
    rf"\b([A-Z][A-Za-z0-9_]*(?:\.[A-Z][A-Za-z0-9_]*)*)\s+(?:(?:public|private|internal|external|immutable|"
    rf"constant|memory|storage|calldata|override|payable|indexed)\s+)*({_IDENT})\s*(?=[;=,)])")
_MAPPING_VAR_RE = re.compile(
    r"\bmapping\s*\((?:[^()]|\((?:[^()]|\([^()]*\))*\))*\)\s*(?:(?:public|private|internal|"
    rf"immutable|constant|storage|memory)\s+)*({_IDENT})\s*(?=[;=,)])")
_USING_RE = re.compile(rf"\busing\s+({_IDENT})\s+for\s+([^;]+?)(?:\s+global)?\s*;")
_USING_GLOBAL_RE = re.compile(r"\busing\s+(\{[^}]*\}|[A-Za-z_]\w*)\s+for\s+([\w.]+)\s+global\s*;")
_BUILTIN_RECV = {"abi", "msg", "block", "tx", "type", "bytes", "string", "super",
                 "address", "payable", "gasleft", "this"}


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


def _paren_end(text: str, open_pos: int) -> int:
    depth = 0
    for i in range(open_pos, len(text)):
        if text[i] == "(":
            depth += 1
        elif text[i] == ")":
            depth -= 1
            if depth == 0:
                return i
    return -1


def _top_split(params: str) -> list[str]:
    """Split a parameter list on commas outside nested parens."""
    out, depth, cur = [], 0, []
    for ch in params:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if ch == "," and depth == 0:
            out.append("".join(cur)); cur = []
        else:
            cur.append(ch)
    out.append("".join(cur))
    return [x.strip() for x in out if x.strip()]


def _arity(params: str) -> int:
    return len(_top_split(params))


def _param_types(params: str) -> list[str]:
    """Normalised type of each parameter: `mapping(...)`, `bytes32`, `Pool.State`."""
    out = []
    for p in _top_split(params):
        if p.startswith("mapping"):
            out.append("mapping")
            continue
        t = re.match(r"[A-Za-z_][\w.]*(?:\[[^\]]*\])*", p)
        out.append(re.sub(r"\s+", "", t.group(0)) if t else "")
    return out


def _using_target(target: str) -> str:
    target = re.sub(r"\s+", "", target)
    return "mapping" if target.startswith("mapping") else target


def _arg_types(bm: str, open_paren: int, contract: "_Span",
               fn_types: dict[str, str]) -> list[str | None]:
    """Best-effort static type of each argument at a call site (None = unknown)."""
    close = _paren_end(bm, open_paren)
    if close < 0:
        return []
    out: list[str | None] = []
    for a in _top_split(bm[open_paren + 1:close]):
        if re.fullmatch(r"\d[\d_]*(?:e\d+)?", a):
            out.append("uint")                       # number literal
        elif re.fullmatch(_IDENT, a):
            out.append(fn_types.get(a) or contract.types.get(a))
        else:
            out.append(None)
    return out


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


_METHOD_RE = re.compile(rf"\.\s*({_IDENT})\s*(?:\{{[^{{}}]*\}})?\s*\(")
_ENCODED_CALL_RE = re.compile(
    rf"\babi\.encodeCall\s*\(\s*([A-Z]\w*)\.({_IDENT})|\b([A-Z]\w*)\.({_IDENT})\.selector\b")
_BUILTIN_CASTS = {"address", "payable", "type", "bytes", "string", "abi", "uint256",
                  "uint", "int", "int256", "bytes32", "bool", "uint8", "uint160"}
_ELEMENTARY_RE = re.compile(
    rf"\b((?:u?int\d*|address|bytes\d*|bool|string))\s+(?:(?:payable|memory|storage|"
    rf"calldata|public|private|internal|immutable|constant)\s+)*({_IDENT})\s*(?=[;=,)])")
_MAPPING_RE = re.compile(
    # value type, optionally named: `mapping(PoolId id => CLPool.State poolState)`
    rf"\bmapping\s*\(\s*[^=]+=>\s*([A-Za-z_][\w.]*)(?:\s+{_IDENT})?\s*\)\s*(?:(?:public|private|internal|"
    rf"immutable|constant)\s+)*({_IDENT})\s*[;=]")
_ARRAY_RE = re.compile(
    rf"\b([A-Z][\w.]*)\s*\[\s*\w*\s*\]\s*(?:(?:public|private|internal|memory|storage|"
    rf"calldata)\s+)*({_IDENT})\s*(?=[;=,)])")
_RETURNS_RE = re.compile(rf"\breturns\s*\(\s*([A-Za-z_][\w.]*)")


_SIG_PARENS_RE = re.compile(
    rf"\b(?:(?:function|modifier|event|error)\s+{_IDENT}|constructor|fallback|receive)\s*\(")


def _top_level(body: str) -> str:
    """Contract body reduced to its state-variable declarations: every {...}
    block (function bodies, struct bodies) and every function / modifier /
    event / error parameter list is blanked, so locals and params never leak.
    `mapping(... => T)` parentheses are kept: they ARE state declarations."""
    out = list(body)
    depth = 0
    for i, ch in enumerate(body):
        if ch == "{":
            depth += 1
        if depth > 0 and out[i] != "\n":
            out[i] = " "
        if ch == "}":
            depth = max(0, depth - 1)
    text = "".join(out)
    for m in _SIG_PARENS_RE.finditer(text):
        k, d = m.end() - 1, 0
        while k < len(out):
            if text[k] == "(":
                d += 1
            elif text[k] == ")":
                d -= 1
                if d == 0:
                    break
            k += 1
        for j in range(m.end() - 1, min(k + 1, len(out))):
            if out[j] != "\n":
                out[j] = " "
    return "".join(out)


def _match_back(s: str, close: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    for i in range(close, -1, -1):
        if s[i] == close_ch:
            depth += 1
        elif s[i] == open_ch:
            depth -= 1
            if depth == 0:
                return i
    return -1


def _ident_before(s: str, pos: int) -> tuple[str | None, int]:
    """Identifier ending just before `pos` (spaces skipped) and its start."""
    j = pos - 1
    while j >= 0 and s[j] in " \t\n":
        j -= 1
    end = j + 1
    while j >= 0 and (s[j].isalnum() or s[j] == "_"):
        j -= 1
    name = s[j + 1:end]
    return (name or None), j + 1


def _arity_at(s: str, open_paren: int) -> int | None:
    depth, commas, saw = 0, 0, False
    for i in range(open_paren, min(len(s), open_paren + 4000)):
        c = s[i]
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
            if depth == 0:
                return commas + 1 if saw else 0
        elif c == "," and depth == 1:
            commas += 1
        elif depth >= 1 and not c.isspace():
            saw = True
    return None


def _receiver_type(bm: str, dot: int, contract: "_Span",
                   fn_types: dict[str, str] | None = None) -> tuple[str, str | None]:
    """What `.method(` at `dot` is called on: ("type", T) | ("library", L) |
    ("this", C) | ("super", C) | ("builtin", None) | ("unknown", None)."""
    j = dot - 1
    while j >= 0 and bm[j] in " \t\n":
        j -= 1
    if j < 0:
        return "unknown", None
    if bm[j] == ")":
        k = _match_back(bm, j, "(", ")")
        head, hstart = _ident_before(bm, k) if k > 0 else (None, 0)
        if not head or (hstart > 0 and bm[hstart - 1] == "."):
            return "unknown", None
        if re.fullmatch(r"u?int\d*|bytes\d+|bool", head):
            return "type", head                      # `uint24(x).validate()`: typed cast
        if head in _BUILTIN_CASTS:
            return "builtin", None
        if head[0].isupper():
            return "type", head                      # IERC20(x) / Pool(address(p))
        rt = contract.returns.get(head)
        return ("type", rt) if rt else ("unknown", None)   # getVault().take(
    if bm[j] == "]":
        k = _match_back(bm, j, "[", "]")
        base, bstart = _ident_before(bm, k) if k > 0 else (None, 0)
        if not base or (bstart > 0 and bm[bstart - 1] == "."):
            return "unknown", None
        t = contract.elem_types.get(base)
        return ("type", t) if t else ("unknown", None)     # pools[id].initialize(
    name, nstart = _ident_before(bm, j + 1)
    if not name:
        return "unknown", None
    if nstart > 0 and bm[nstart - 1] == ".":
        return "unknown", None                       # a.b.c( — member of a member
    if name == "this":
        return "this", contract.name
    if name == "super":
        return "super", contract.name
    if name in ("abi", "msg", "block", "tx", "type", "bytes", "string"):
        return "builtin", None
    if fn_types and name in fn_types:
        return "type", fn_types[name]           # parameter / local of this function
    if name in contract.types:
        return "type", contract.types[name]     # state variable
    if name[0].isupper():
        return "library", name                       # Lib.fn( / Contract.fn(
    return "var", name                               # maybe an inherited state variable


def _calls(ex: Extraction, rel: str, starts: list[int], masked: str, open_pos: int,
           close_pos: int, contract: "_Span", key: str, name: str,
           events: dict[str, str], fn_types: dict[str, str] | None = None) -> None:
    fn_types = fn_types or {}
    bm = masked[open_pos:close_pos + 1]
    member_at: set[int] = set()
    for mm in _METHOD_RE.finditer(bm):
        meth = mm.group(1)
        member_at.add(mm.start(1))
        line = _line_for(starts, open_pos + mm.start(1))
        arity = _arity_at(bm, mm.end() - 1)
        kind, t = _receiver_type(bm, mm.start(), contract, fn_types)
        if kind == "builtin":
            continue                                 # abi.encode, address(x).call
        if kind == "super":
            ex.raw_calls.append(RawCall(key, meth, cls=f"super:{t}", file=rel,
                                        line=line, arity=arity))
            continue
        if kind == "library":
            ex.raw_calls.append(RawCall(key, meth, cls=t, file=rel, line=line, arity=arity))
            continue
        if kind == "this":
            kind = "type"
        if kind == "var":
            # `vault.settle()` with `vault` declared in a base contract: the
            # linker types it from the inherited state variable; the bare-name
            # link below is only a fallback and is dropped if that succeeds
            ex.raw_refs.append(RawRef("dispatch", key, meth, field=meth, prev=t,
                                      file=rel, line=line, arity=arity))
            ex.raw_calls.append(RawCall(key, meth, file=rel, line=line, arity=arity,
                                        fallback=True))
            continue
        if kind == "type":
            libs = contract.using.get(_using_target(t or ""), []) + contract.using.get("*", [])
        else:
            # receiver not typed (`self.ticks.update(`, `pools[id].positions.get(`):
            # any library this contract attaches may be meant
            libs = [lib for ls in contract.using.values() for lib in ls]
        libs = list(dict.fromkeys(libs))
        if libs:
            # ONE call site, every attached library a candidate: the linker
            # keeps those whose `add(self, ...)` fits the receiver and arguments
            # (`using Packed for bytes32; using Tree for bytes32; x.add(y)`)
            ex.raw_calls.append(RawCall(
                key, meth, cls="lib:" + ",".join(libs), file=rel, line=line,
                arity=None if arity is None else arity + 1,
                types=[t if kind == "type" else None]
                + _arg_types(bm, mm.end() - 1, contract, fn_types)))
        if kind == "type" and t and t[0].isupper() and "." not in t:
            ex.raw_refs.append(RawRef("dispatch", key, meth, field=meth, stype=t,
                                      file=rel, line=line, arity=arity))
        elif kind == "type" and t and not t[0].isupper():
            pass                                     # uint/address: only `using for` libs
        elif not libs or kind == "unknown":
            # receiver type unknown: keep the bare-name link (never drop a call);
            # withdrawn if a library candidate above resolves
            ex.raw_calls.append(RawCall(key, meth, file=rel, line=line, arity=arity,
                                        fallback=bool(libs)))
    for em in _ENCODED_CALL_RE.finditer(bm):
        # `abi.encodeCall(IHooks.beforeSwap, ...)` / `IHooks.beforeSwap.selector`:
        # a call made through a low-level call — still a call to that slot
        t, meth = em.group(1) or em.group(3), em.group(2) or em.group(4)
        ex.raw_refs.append(RawRef("dispatch", key, meth, field=meth, stype=t, file=rel,
                                  line=_line_for(starts, open_pos + em.start())))
    for nm in _NEW_RE.finditer(bm):
        ex.raw_calls.append(RawCall(key, "constructor", cls=nm.group(1), file=rel,
                                    line=_line_for(starts, open_pos + nm.start()),
                                    arity=_arity_at(bm, bm.find("(", nm.end() - 1))))
    for cm in _BARE_CALL_RE.finditer(bm):
        call = cm.group(1)
        # `call == name` is NOT skipped: with overloads, `_safeMint(a, b)` calling
        # `_safeMint(a, b, "")` is another function; the linker drops true self-calls
        if (cm.start(1) in member_at or call in _CALL_SKIP or call in events
                or call in _BUILTIN_RECV or call in _BUILTIN_CASTS):
            continue
        prev = bm[:cm.start(1)].rstrip()
        if prev.endswith("new"):
            continue                                 # handled as a constructor call
        ex.raw_calls.append(RawCall(key, call, cls=contract.name or None, file=rel,
                                    line=_line_for(starts, open_pos + cm.start()),
                                    arity=_arity_at(bm, bm.find("(", cm.end() - 1))))


def _attrs(text: str) -> tuple[str | None, str | None, list[str]]:
    # `returns (bytes32)` / `override(A, B)` are not modifier invocations
    text = re.sub(r"\b(?:returns|override)\s*" + _PARAMS, " ", text)
    while re.search(r"\([^()]*\)", text):   # `checkDeadline(f(x))`: args are not modifiers
        text = re.sub(r"\([^()]*\)", " ", text)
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


def _header_end(masked: str, pos: int, limit: int) -> int:
    """From just after a parameter list: the `{` that opens the body or the
    `;` of a bodiless declaration, whichever comes first outside parentheses
    (`chk(Cfg({fee: 1}))` in the header has braces of its own). -1 if none."""
    depth = 0
    for k in range(pos, limit):
        ch = masked[k]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif depth == 0 and ch in "{;":
            return k
    return -1


def _nesting(body: str) -> bytearray:
    """For each position of a contract body: is it inside any (...) or {...}?"""
    out = bytearray(len(body) + 1)
    depth = 0
    for i, ch in enumerate(body):
        if ch in "({":
            out[i] = 1 if depth else 0
            depth += 1
        elif ch in ")}":
            depth = max(0, depth - 1)
            out[i] = 1 if depth else 0
        else:
            out[i] = 1 if depth else 0
    return out


def _state_access(ex: Extraction, rel: str, starts: list[int], masked: str,
                  open_pos: int, close_pos: int, contract: _Span, key: str,
                  sig: str, state_vars: dict[str, str]) -> list[str] | None:
    """Record what one function / modifier body does to state: `reads` edges
    for this contract's own variables, and one `sol_state` reference per
    written name. Writes go through the linker because the variable may be
    declared in a base contract in another file."""
    acc = sol_state.access(sig, masked[open_pos:close_pos + 1])
    for name, w in sorted(acc["writes"].items()):
        for via, pos in w.get("vias") or [(w["via"], w["pos"])]:
            ex.raw_refs.append(RawRef(
                "sol_state", key, name, field=via, recv=contract.key, value=w["how"],
                file=rel, line=_line_for(starts, open_pos + pos)))
    for cname, name, pos in acc["qualified"]:      # `Base.total = x`
        ex.raw_refs.append(RawRef(
            "sol_state", key, name, prev=cname, recv=contract.key, value="direct",
            file=rel, line=_line_for(starts, open_pos + pos)))
    for name, pos in sorted(acc["reads"].items()):
        w = acc["writes"].get(name)
        if name in state_vars and not (w and w["how"] == "direct"):
            ex.edges.append(EdgeRec(key, state_vars[name], "reads", "EXTRACTED",
                                    0.8, 0.8, rel, _line_for(starts, open_pos + pos)))
    return acc["returns_storage"]


def _function_like(ex: Extraction, rel: str, lines: list[str], masked: str,
                   text: str, starts: list[int], contract: _Span,
                   regex: re.Pattern, kind: str, name_override: str | None,
                   events: dict[str, str], state_vars: dict[str, str],
                   modifiers: set[str], taken: set[str] | None = None,
                   skip: list[tuple[int, int]] | None = None) -> None:
    body_mask = masked[contract.start:contract.end]
    taken = taken if taken is not None else set()
    nested = _nesting(body_mask)
    for m in regex.finditer(body_mask):
        abs_start = contract.start + m.start()
        if skip and any(lo <= abs_start < hi for lo, hi in skip):
            continue                          # inside a contract (free-function pass)
        if not skip and nested[m.start()]:
            # not a declaration of this contract: a function TYPE in a parameter
            # list (`function(uint) view returns (uint) op`), or a Yul function
            # inside an assembly block
            continue
        name = name_override or m.group(1)
        attr_group = 1 if name_override else 2
        attr_text = m.group(attr_group) or ""
        start_line = _line_for(starts, abs_start)
        # `function _x() internal virtual;` has NO body — never borrow the next one
        bodiless = m.group(0).rstrip().endswith(";")
        open_pos = -1 if bodiless else masked.find("{", contract.start + m.end() - 1,
                                                     contract.end)
        if attr_text.count("(") != attr_text.count(")"):
            # the regex stopped at a brace inside the header: `mod(Cfg({a: 1})) {`
            attr_lo = contract.start + m.start(attr_group)
            end = _header_end(masked, attr_lo, contract.end)
            attr_text = masked[attr_lo:end if end >= 0 else contract.end]
            bodiless = end < 0 or masked[end] == ";"
            open_pos = -1 if bodiless else end
        if open_pos == -1:
            end_line = start_line
            body = ""
        else:
            close_pos = _brace_end(masked, open_pos)
            end_line = _line_for(starts, close_pos)
            body = text[open_pos:close_pos + 1]

        qual = f"{contract.name}.{name}" if contract.name else name   # free function
        key = node_key(rel, qual)
        if key in taken:                      # overloads: f(a) / f(a, b)
            key = node_key(rel, f"{qual}@{start_line}")
        taken.add(key)
        p_open = body_mask.find("(", m.start())
        p_close = _paren_end(body_mask, p_open) if p_open >= 0 else -1
        params = body_mask[p_open + 1:p_close] if p_open >= 0 and p_close > p_open else ""
        visibility, mutability, guards = _attrs(attr_text)
        meta = {"contract": contract.name or None, "arity": _arity(params)}
        ptypes = _param_types(params)
        if ptypes:
            meta["param_types"] = ptypes
        if re.search(r"\bstorage\b", params):
            meta["storage_params"] = True         # it can write what it is handed
        rm = _RETURNS_RE.search(attr_text)
        if rm and kind == "function":
            meta["returns"] = rm.group(1)
        if not contract.name:
            meta["free"] = True
            meta.pop("entrypoint", None)          # free functions are internal helpers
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
            if guard in state_vars or guard in events:
                continue                      # a word of the header, not a modifier
            if guard not in modifiers:
                # placeholder for a modifier this file does not declare; the
                # linker resolves the invocation through the inheritance chain
                # and only falls back to (and otherwise deletes) the placeholder
                ex.nodes.append(NodeRec(
                    node_key(rel, f"{contract.name}.{guard}"), guard, "modifier", rel,
                    start_line, start_line, guard, None,
                    {"unresolved": True, "source": "modifier_invocation"}))
                modifiers.add(guard)
            ex.raw_calls.append(RawCall(key, guard, cls=contract.name or None, file=rel,
                                        line=start_line, guard=True))

        for ev in set(_EMIT_RE.findall(body)):
            if ev in events:
                ex.edges.append(EdgeRec(key, events[ev], "emits", "EXTRACTED",
                                        1.0, 1.0, rel, start_line))

        if open_pos != -1 and contract.name:
            returns_storage = _state_access(
                ex, rel, starts, masked, open_pos, close_pos, contract, key,
                "(" + params + ") " + attr_text, state_vars)
            if returns_storage is not None:
                meta["returns_storage"] = returns_storage

        for label, pat in _CAUTION_PATTERNS:
            for cm in pat.finditer(body):
                line = _line_for(starts, open_pos + cm.start()) if open_pos >= 0 else start_line
                snippet = lines[line - 1].strip()[:160] if 1 <= line <= len(lines) else label
                ex.chunks.append(ChunkRec(
                    key, rel, line, line,
                    f"CAUTION({label}) {rel}:{line}: {snippet}", kind="caution"))

        if open_pos == -1:
            continue
        # local variable / parameter types belong to THIS function only
        fn_text = masked[abs_start:close_pos + 1]
        fn_types: dict[str, str] = {}
        for rx in (_VAR_DECL_RE, _ELEMENTARY_RE):
            for vm in rx.finditer(fn_text):
                fn_types[vm.group(2)] = vm.group(1)
        for vm in _MAPPING_VAR_RE.finditer(fn_text):     # `mapping(..) storage self`
            fn_types[vm.group(1)] = "mapping"
        _calls(ex, rel, starts, masked, open_pos, close_pos, contract, key, name, events,
               fn_types)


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
        line = _line_for(starts, m.start())
        ex.raw_imports.append(RawImport(rel, m.group(1), None, None, line))
        braces = re.match(r"import\s*\{([^}]*)\}", m.group(0))
        for part in (braces.group(1).split(",") if braces else []):
            am = re.fullmatch(rf"\s*({_IDENT})\s+as\s+({_IDENT})\s*", part)
            if am:                            # `{Helper as H}`: H means Helper here
                ex.raw_imports.append(RawImport(rel, m.group(1), am.group(1),
                                                am.group(2), line))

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
        state = _top_level(body)              # state declarations only, no locals/params
        for vm in _VAR_DECL_RE.finditer(state):
            c.types.setdefault(vm.group(2), vm.group(1))
        for vm in _ELEMENTARY_RE.finditer(state):
            c.types.setdefault(vm.group(2), vm.group(1))
        for vm in _MAPPING_RE.finditer(state):
            c.elem_types.setdefault(vm.group(2), vm.group(1))
        for vm in _MAPPING_VAR_RE.finditer(state):
            c.types[vm.group(1)] = "mapping"           # `positions.get(` on the mapping
        for vm in _ARRAY_RE.finditer(state):
            c.elem_types.setdefault(vm.group(2), vm.group(1))
        for fm in _FUNCTION_RE.finditer(body):
            rm = _RETURNS_RE.search(fm.group(2) or "")
            if rm:
                c.returns.setdefault(fm.group(1), rm.group(1))
        # `using L for T` inside ANOTHER contract of this file does not apply here
        file_level = _top_level_file(masked, [(x.start - 1, x.end + 1) for x in contracts])
        for um in list(_USING_RE.finditer(body)) + list(_USING_RE.finditer(file_level)):
            target = _using_target(um.group(2))
            c.using.setdefault(target, []).append(um.group(1))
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

        for decl in sol_state.declarations(body):
            name = decl["name"]
            line = _line_for(starts, c.start + decl["start"])
            end_line = _line_for(starts, c.start + decl["end"])
            key = node_key(rel, f"{c.name}.{name}")
            if name in state_vars:
                continue
            state_vars[name] = key
            vmeta = {"contract": c.name, "type": decl["type"],
                     "decl_type": decl["decl_type"]}
            for flag in ("constant", "immutable"):
                if decl[flag]:
                    vmeta[flag] = True
            if decl["visibility"]:
                vmeta["visibility"] = decl["visibility"]
            ex.nodes.append(NodeRec(
                key, name, "state_var", rel, line, end_line,
                _signature(lines, _line_for(starts, c.start + decl["name_pos"]), name),
                None, vmeta))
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
            open_m = c.start + m.end() - 1
            if masked[open_m] == "{":
                close_m = _brace_end(masked, open_m)
                ex.chunks.extend(make_chunks(key, rel, lines, line, _line_for(starts, close_m)))
                params_m = masked[c.start + m.start():open_m]
                m_types = {vm.group(2): vm.group(1) for rx in (_VAR_DECL_RE, _ELEMENTARY_RE)
                           for vm in rx.finditer(params_m)}
                # `modifier onlyOwner() { _checkOwner(); _; }`: what it calls
                _calls(ex, rel, starts, masked, open_m, close_m, c, key, name, events, m_types)
                # `modifier nonReentrant() { _status = 2; _; _status = 1; }`
                _state_access(ex, rel, starts, masked, open_m, close_m, c, key,
                              params_m, state_vars)
            else:
                ex.chunks.extend(make_chunks(key, rel, lines, line, line))

        taken: set[str] = set()
        _function_like(ex, rel, lines, masked, text, starts, c, _FUNCTION_RE,
                       "function", None, events, state_vars, modifiers, taken)
        _function_like(ex, rel, lines, masked, text, starts, c, _CONSTRUCTOR_RE,
                       "constructor", "constructor", events, state_vars, modifiers, taken)
        _function_like(ex, rel, lines, masked, text, starts, c, _FALLBACK_RE,
                       "fallback", "fallback", events, state_vars, modifiers, taken)
        _function_like(ex, rel, lines, masked, text, starts, c, _RECEIVE_RE,
                       "receive", "receive", events, state_vars, modifiers, taken)
        _function_like(ex, rel, lines, masked, text, starts, c, _OLD_FALLBACK_RE,
                       "fallback", "fallback", events, state_vars, modifiers, taken)

    # free (file-level) functions: `function toBalanceDelta(...) pure returns (...)`
    spans = [(c.start - 1, c.end + 1) for c in contracts]
    free = _Span("", file_key, 0, len(masked))
    for um in _USING_RE.finditer(_top_level_file(masked, spans)):
        target = um.group(2).strip()
        free.using.setdefault(_using_target(target), []).append(um.group(1))
    _function_like(ex, rel, lines, masked, text, starts, free, _FUNCTION_RE, "function",
                   None, {}, {}, set(), set(), skip=spans)
    # `using L for T global;` / `using {f, g as +} for T global;` apply in EVERY
    # file that sees T: the linker distributes them
    for gm in _USING_GLOBAL_RE.finditer(masked):
        for lib in re.findall(_IDENT, re.sub(r"\bas\s+\S+", " ", gm.group(1))):
            ex.raw_refs.append(RawRef("using_global", file_key, lib,
                                      stype=gm.group(2).strip(), file=rel,
                                      line=_line_for(starts, gm.start())))

    # enums and `type X is uint256` are value types: a state variable of such
    # a type cannot be written through a reference handed to other code
    for vm in re.finditer(rf"\b(?:enum\s+({_IDENT})\s*\{{|type\s+({_IDENT})\s+is\b)", masked):
        ex.raw_refs.append(RawRef("sol_valtype", file_key, vm.group(1) or vm.group(2),
                                  file=rel, line=_line_for(starts, vm.start())))
    # a struct IS a reference type, whatever else carries the same name
    for vm in re.finditer(rf"\bstruct\s+({_IDENT})\s*\{{", masked):
        ex.raw_refs.append(RawRef("sol_struct", file_key, vm.group(1),
                                  file=rel, line=_line_for(starts, vm.start())))

    return ex


def _top_level_file(masked: str, spans: list[tuple[int, int]]) -> str:
    out = list(masked)
    for lo, hi in spans:
        for i in range(max(lo, 0), min(hi, len(out))):
            if out[i] != "\n":
                out[i] = " "
    return "".join(out)
