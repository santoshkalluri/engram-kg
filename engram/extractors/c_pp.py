"""Small C preprocessor / initializer model for the C extractor.

Only what call-graph extraction needs, all file-local and bounded:

- `MacroTable`: every `#define` / `#undef` of a file, in order, so a use at
  a given position sees the definitions active there. Several live
  definitions of one name (`#ifdef X #define op(n) vt_##n #else #define
  op(n) vmx_##n #endif`) are CONFIG ALTERNATIVES: the first is the primary
  expansion, the others are expanded on request and labelled.
- `expand()`: function-like / object-like expansion with `##` pasting,
  `#` stringizing, variadic parameters (`x...`, `__VA_ARGS__`) and C's
  no-recursion rule; `expand_mapped()` also maps every output character back
  to the source position of the macro use that produced it (line numbers).
- `struct_layouts()`: ordered member lists of the structs defined in a file,
  so positional / nested initializer braces get their struct type
  (`struct group_dual { struct opcode mod012[8]; ... }`).
- `walk_initializer()`: walks a `{...}` initializer with those layouts and
  reports every function-like value with the (struct, field) it lands in.
- `config_off_lines()`: lines compiled only when a Kconfig option is OFF
  (`#else` of `#ifdef CONFIG_X`, `#ifndef CONFIG_X`, `#if !IS_ENABLED(..)`):
  definitions there are config stubs.
"""

from __future__ import annotations

import bisect
import re
from dataclasses import dataclass, field

_IDENT = r"[A-Za-z_][A-Za-z0-9_]*"
_IDENT_RE = re.compile(rf"(?<!\w){_IDENT}")
_DEFINE_RE = re.compile(rf"^[ \t]*#[ \t]*(define|undef)[ \t]+({_IDENT})(\()?", re.MULTILINE)
_BODY_TOKEN_RE = re.compile(rf"##|#|{_IDENT}|\s+|.", re.DOTALL)

MAX_EXPANSION = 2_000_000        # characters per expanded span: beyond, give up
MAX_DEPTH = 48


@dataclass
class MacroDef:
    name: str
    params: list[str] | None          # None = object-like
    variadic: str | None              # name the variadic arguments bind to
    body: str
    pos: int
    end: int                          # end of the #define (body included)


@dataclass
class _Event:
    pos: int
    mdef: MacroDef | None             # None = #undef


class MacroTable:
    def __init__(self, masked: str):
        self.events: dict[str, list[_Event]] = {}
        self.defs: list[MacroDef] = []
        for m in _DEFINE_RE.finditer(masked):
            name = m.group(2)
            if m.group(1) == "undef":
                self.events.setdefault(name, []).append(_Event(m.start(), None))
                continue
            params, variadic, body_start = None, None, m.end()
            if m.group(3):
                close = masked.find(")", m.end())
                if close < 0:
                    continue
                params = []
                for p in masked[m.end():close].split(","):
                    p = p.strip()
                    if not p:
                        continue
                    if p == "...":
                        variadic = "__VA_ARGS__"
                        params.append(variadic)
                    elif p.endswith("..."):
                        variadic = p[:-3].strip()
                        params.append(variadic)
                    else:
                        params.append(p)
                body_start = close + 1
            body, end = _logical_line(masked, body_start)
            d = MacroDef(name, params, variadic, body.strip(), m.start(), end)
            self.defs.append(d)
            self.events.setdefault(name, []).append(_Event(m.start(), d))
        self._starts = sorted((d.pos, d.end, d) for d in self.defs)
        self._start_keys = [s[0] for s in self._starts]

    def __contains__(self, name: str) -> bool:
        return name in self.events

    def active(self, name: str, pos: int) -> list[MacroDef]:
        """Definitions of `name` visible at `pos`: those after the last
        `#undef` before it (primary first). A use before any definition
        still sees the file's first group (macros used in a function body
        above the #define are rare; better than nothing)."""
        evs = self.events.get(name)
        if not evs:
            return []
        live: list[MacroDef] = []
        for e in evs:
            if e.pos > pos:
                break
            if e.mdef is None:
                live = []
            else:
                live.append(e.mdef)
        if not live and evs[0].pos > pos:
            for e in evs:
                if e.mdef is None:
                    break
                live.append(e.mdef)
        return live

    def enclosing(self, pos: int) -> MacroDef | None:
        """The #define whose text contains `pos`."""
        i = bisect.bisect_right(self._start_keys, pos) - 1
        if i >= 0 and self._starts[i][0] <= pos <= self._starts[i][1]:
            return self._starts[i][2]
        return None


def _logical_line(text: str, pos: int) -> tuple[str, int]:
    """Text from `pos` to the end of the line, following `\\` continuations
    (removed). Returns (text, end position)."""
    out = []
    while True:
        nl = text.find("\n", pos)
        seg = text[pos:] if nl < 0 else text[pos:nl]
        if nl >= 0 and seg.rstrip().endswith("\\"):
            out.append(seg.rstrip()[:-1])
            pos = nl + 1
            continue
        out.append(seg)
        return " ".join(out), (len(text) if nl < 0 else nl)


def paren_end(text: str, open_pos: int) -> int:
    depth = 0
    for i in range(open_pos, len(text)):
        c = text[i]
        if c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
            if depth == 0:
                return i
    return -1


def split_top(text: str, sep: str = ",") -> list[tuple[int, int]]:
    """(start, end) spans of `text` split at top-level `sep` (outside (), [], {})."""
    out, depth, start = [], 0, 0
    for i, c in enumerate(text):
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
        elif c == sep and depth == 0:
            out.append((start, i))
            start = i + 1
    out.append((start, len(text)))
    return out


class _Budget(Exception):
    pass


class Expander:
    """Expands file-local macros. `choice` picks a config alternative per
    macro name (index into its active definitions; default 0 = primary).
    `seen_multi` collects names that HAD alternatives during expansion."""

    def __init__(self, table: MacroTable, pos: int, choice: dict[str, int] | None = None):
        self.table = table
        self.pos = pos
        self.choice = choice or {}
        self.seen_multi: set[str] = set()
        self.used: set[str] = set()
        self.size = 0

    def lookup(self, name: str) -> MacroDef | None:
        defs = self.table.active(name, self.pos)
        if not defs:
            return None
        if len(defs) > 1:
            self.seen_multi.add(name)
        k = self.choice.get(name, 0)
        return defs[k] if k < len(defs) else defs[0]

    # -- core ------------------------------------------------------------------
    def expand(self, text: str, hide: frozenset = frozenset(), depth: int = 0) -> str:
        if depth > MAX_DEPTH:
            raise _Budget()
        out: list[str] = []
        i, n = 0, len(text)
        while True:
            m = _IDENT_RE.search(text, i)
            if m is None:
                out.append(text[i:])
                break
            out.append(text[i:m.start()])
            rep, j = self._invoke(text, m, hide, depth)
            out.append(rep)
            i = j
        res = "".join(out)
        self.size += len(res)
        if self.size > MAX_EXPANSION:
            raise _Budget()
        return res

    def _invoke(self, text: str, m: re.Match, hide: frozenset, depth: int) -> tuple[str, int]:
        """Expansion of the identifier at `m` (and its argument list, if a
        function-like macro): (replacement text, position after the use)."""
        name = m.group(0)
        md = None if name in hide else self.lookup(name)
        if md is None:
            return name, m.end()
        if md.params is None:
            self.used.add(name)
            return self.expand(md.body, hide | {name}, depth + 1), m.end()
        k = m.end()
        while k < len(text) and text[k] in " \t\n":
            k += 1
        if k >= len(text) or text[k] != "(":
            return name, m.end()               # function-like name without a call
        close = paren_end(text, k)
        if close < 0:
            return name, m.end()
        inner = text[k + 1:close]
        args = [inner[a:b].strip() for a, b in split_top(inner)]
        self.used.add(name)
        body = self._substitute(md, args, hide, depth)
        return self.expand(body, hide | {name}, depth + 1), close + 1

    def _substitute(self, md: MacroDef, args: list[str], hide: frozenset, depth: int) -> str:
        params = md.params or []
        bind: dict[str, str] = {}
        for i, p in enumerate(params):
            if p == md.variadic:
                bind[p] = ", ".join(a for a in args[i:])
                break
            bind[p] = args[i] if i < len(args) else ""
        toks = _BODY_TOKEN_RE.findall(md.body)
        sig = [i for i, t in enumerate(toks) if not t.isspace()]
        pos_in_sig = {ti: si for si, ti in enumerate(sig)}

        def neighbour(ti: int, step: int) -> str | None:
            si = pos_in_sig[ti] + step
            return toks[sig[si]] if 0 <= si < len(sig) else None

        out: list[str] = []
        skip_next_param = False
        for ti, t in enumerate(toks):
            if t.isspace():
                out.append(t)
                continue
            if t == "#" and neighbour(ti, 1) in bind:
                skip_next_param = True                 # `#x`: stringize
                out.append('""')
                continue
            if t in bind:
                if skip_next_param:
                    skip_next_param = False
                    continue
                if neighbour(ti, -1) == "##" or neighbour(ti, 1) == "##":
                    out.append(bind[t])                # pasted: the raw argument
                else:
                    out.append(self.expand(bind[t], hide, depth + 1))
                continue
            out.append(t)
        return re.sub(r"\s*##\s*", "", "".join(out))


def expand_mapped(table: MacroTable, text: str, base: int,
                  choice: dict[str, int] | None = None
                  ) -> tuple[str, list[tuple[int, int, bool]], Expander] | None:
    """Expand the file-local macros used in `text` (which starts at source
    position `base`). Returns (expanded text, segments, expander) where each
    segment (out_start, src_pos, verbatim) maps output back to the source;
    None when the expansion blows its budget."""
    ex = Expander(table, base, choice)
    out: list[str] = []
    segs: list[tuple[int, int, bool]] = []
    olen = 0
    i = 0                                # start of the pending verbatim text

    def emit(chunk: str, src: int, verbatim: bool) -> None:
        nonlocal olen
        if chunk:
            segs.append((olen, src, verbatim))
            out.append(chunk)
            olen += len(chunk)
    try:
        for m in _IDENT_RE.finditer(text):
            if m.start() < i or m.group(0) not in table:
                continue
            emit(text[i:m.start()], base + i, True)
            rep, j = ex._invoke(text, m, frozenset(), 0)
            emit(rep, base + m.start(), rep == m.group(0))
            i = j
    except (_Budget, RecursionError):
        return None
    emit(text[i:], base + i, True)
    return "".join(out), segs, ex


def source_pos(segs: list[tuple[int, int, bool]], out_pos: int) -> int:
    keys = [s[0] for s in segs]
    i = bisect.bisect_right(keys, out_pos) - 1
    if i < 0:
        return segs[0][1] if segs else 0
    start, src, verbatim = segs[i]
    return src + (out_pos - start) if verbatim else src


# -- struct layouts ------------------------------------------------------------------
@dataclass
class Field:
    name: str
    ftype: str | None                 # struct/union/typedef name; None = scalar / fn pointer
    rank: int = 0                     # array dimensions
    pointer: bool = False
    anon: bool = False                # member of an anonymous aggregate
    # `int (*change)(...)`: a function-pointer member. `pointer and ftype is
    # None` is NOT this: `char *name` / `void *priv` also have no struct type
    fnptr: bool = False


@dataclass
class Layout:
    order: list[Field] = field(default_factory=list)       # positional members
    flat: dict[str, Field] = field(default_factory=dict)   # + anonymous-aggregate members
    kind: str | None = None                                # "struct" / "union"
    # (`struct` keyword pos, `{` pos, `}` pos) in the masked text: member
    # nodes are placed inside the body that produced this layout
    span: tuple[int, int, int] | None = None


_STRUCT_OPEN_RE = re.compile(rf"\b(struct|union)\s+({_IDENT})\s*\{{")
_TYPE_SKIP = {"const", "volatile", "static", "unsigned", "signed", "struct", "union", "enum",
              "register", "extern"}
_SCALARS = {"void", "char", "int", "long", "short", "float", "double", "bool", "_Bool",
            "u8", "u16", "u32", "u64", "s8", "s16", "s32", "s64", "size_t", "ssize_t",
            "__u8", "__u16", "__u32", "__u64", "__s8", "__s16", "__s32", "__s64",
            "uint8_t", "uint16_t", "uint32_t", "uint64_t", "int8_t", "int16_t",
            "int32_t", "int64_t", "uintptr_t", "gfn_t", "gpa_t", "gva_t", "hpa_t",
            "unsigned", "signed"}


def brace_end(text: str, open_pos: int) -> int:
    depth = 0
    for i in range(open_pos, len(text)):
        c = text[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return i
    return len(text) - 1


def _members(body: str, owner: str, lay: Layout, anon: bool = False) -> None:
    """Parse the member declarations of a struct/union body into `lay`."""
    depth, start = 0, 0
    segs: list[str] = []
    i = 0
    while i < len(body):
        c = body[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
        elif c == ";" and depth == 0:
            segs.append(body[start:i])
            start = i + 1
        i += 1
    for seg in segs:
        seg = "\n".join(ln for ln in seg.split("\n") if not ln.lstrip().startswith("#")).strip()
        if not seg:
            continue
        ob = seg.find("{")
        if ob >= 0:
            cb = brace_end(seg, ob)
            inner = seg[ob + 1:cb]
            tail = seg[cb + 1:]
            head = seg[:ob]
            named = re.search(rf"\b(?:struct|union)\s+({_IDENT})\s*$", head)
            tm = re.match(rf"\s*\**\s*({_IDENT})\s*((?:\[[^\]]*\]\s*)*)", tail)
            if tm:                                    # `union { ... } u;`
                ftype = named.group(1) if named else owner
                f = Field(tm.group(1), ftype, tm.group(2).count("["), "*" in tail[:tm.start(1)],
                          anon=named is None)
                if not anon:
                    lay.order.append(f)
                lay.flat.setdefault(f.name, f)
                if named is None:
                    _members(inner, owner, lay, anon=True)     # flattened members
            else:                                     # C11 anonymous member
                _members(inner, owner, lay, anon=True)
            continue
        fp = re.search(rf"\(\s*\*\s*({_IDENT})\s*\)", seg)
        if fp:
            f = Field(fp.group(1), None, 0, True, anon, fnptr=True)
            if not anon:
                lay.order.append(f)
            lay.flat.setdefault(f.name, f)
            continue
        parts = [seg[a:b] for a, b in split_top(seg)]
        first = parts[0]
        words = re.findall(rf"{_IDENT}|\*|\[[^\]]*\]|:", first)
        tm = re.search(rf"\b(?:struct|union|enum)\s+({_IDENT})", first)
        decl_m = re.search(rf"(\**)\s*({_IDENT})\s*((?:\[[^\]]*\]\s*)*)(?::[^,]*)?\s*$", first)
        if not decl_m:
            continue
        if tm:
            base = tm.group(1)
        else:
            cand = [w for w in words if re.fullmatch(_IDENT, w) and w not in _TYPE_SKIP
                    and not w.startswith("__")]
            base = cand[0] if len(cand) >= 2 else None
        if base in _SCALARS:
            base = None
        for k, p in enumerate(parts):
            dm = decl_m if k == 0 else re.search(
                rf"(\**)\s*({_IDENT})\s*((?:\[[^\]]*\]\s*)*)(?::[^,]*)?\s*$", p)
            if not dm:
                continue
            f = Field(dm.group(2), base, dm.group(3).count("["), bool(dm.group(1)), anon)
            if not anon:
                lay.order.append(f)
            lay.flat.setdefault(f.name, f)


def struct_layouts(masked: str) -> dict[str, Layout]:
    out: dict[str, Layout] = {}
    for m in _STRUCT_OPEN_RE.finditer(masked):
        name = m.group(2)
        if name in out:
            continue
        ob = m.end() - 1
        cb = brace_end(masked, ob)
        lay = Layout(kind=m.group(1), span=(m.start(), ob, cb))
        try:
            _members(masked[ob + 1:cb], name, lay)
        except RecursionError:
            continue
        out[name] = lay
    return out


# -- initializer walk ------------------------------------------------------------------
_DESIG_PREFIX_RE = re.compile(rf"\s*((?:(?:\.\s*{_IDENT}|\[[^\]=]*\])\s*)+)=")
_CAST_RE = re.compile(rf"\(\s*(?:(?:const|volatile|struct|union|enum|unsigned|signed)\s+)*"
                      rf"{_IDENT}(?:\s*\*)*\s*\)")


def value_ident(expr: str) -> tuple[str, bool] | None:
    """`em_mov`, `(em_mov)`, `&fops`, `(void *)fn` -> (ident, address_taken).
    Anything else (flags, calls, arithmetic) -> None."""
    s = expr.strip()
    amp = False
    for _ in range(8):
        if s.startswith("(") and paren_end(s, 0) == len(s) - 1:
            s = s[1:-1].strip()
            continue
        cm = _CAST_RE.match(s)
        if cm and cm.end() < len(s):
            s = s[cm.end():].strip()
            continue
        if s.startswith("&"):
            amp = True
            s = s[1:].strip()
            continue
        break
    if re.fullmatch(_IDENT, s):
        return s, amp
    return None


@dataclass
class InitHit:
    field: str | None          # slot field; None = positional table entry
    ident: str
    amp: bool
    stype: str | None          # struct type that owns `field`
    pos: int                   # position in the walked text
    depth: int                 # brace depth (1 = top level)
    in_array: bool             # an element of an array (table entry)


def walk_initializer(text: str, open_pos: int, stype: str | None, rank: int,
                     layouts: dict[str, Layout], out: list[InitHit], depth: int = 1) -> None:
    """Walk the brace at `open_pos` whose object is `stype` (rank > 0: an
    array of it with that many dimensions) and append every identifier value."""
    if depth > 24:
        return
    close = brace_end(text, open_pos)
    inner = text[open_pos + 1:close]
    lay = layouts.get(stype) if stype and rank == 0 else None
    idx = 0
    for a, b in split_top(inner):
        a0 = open_pos + 1 + a
        seg = inner[a:b]
        if not seg.strip():
            continue
        dm = _DESIG_PREFIX_RE.match(seg)
        chain: list[str] = []
        vstart = 0
        if dm:
            chain = re.findall(rf"\.\s*({_IDENT})|\[[^\]=]*\]", dm.group(1))
            chain = [c if c else "[]" for c in chain]
            vstart = dm.end()
        owner, fname, finfo = stype, None, None
        if rank > 0:
            owner = None
        elif chain and chain[0] != "[]":
            cur = stype
            for hop in chain[:-1]:
                f = layouts[cur].flat.get(hop) if cur in layouts else None
                cur = f.ftype if f and f.ftype else None
            owner, fname = cur, chain[-1]
            finfo = layouts[cur].flat.get(fname) if cur in layouts else None
            if lay is not None:
                names = [f.name for f in lay.order]
                if chain[0] in names:
                    idx = names.index(chain[0]) + 1
        elif lay is not None:
            if idx < len(lay.order):
                finfo = lay.order[idx]
                fname = finfo.name
            idx += 1
        vtext = seg[vstart:]
        lead = len(vtext) - len(vtext.lstrip())
        vpos = a0 + vstart + lead
        if vtext.strip().startswith("{"):
            if rank > 0:
                walk_initializer(text, vpos, stype, rank - 1, layouts, out, depth + 1)
            elif finfo is not None and finfo.ftype and not finfo.pointer:
                walk_initializer(text, vpos, finfo.ftype, finfo.rank, layouts, out, depth + 1)
            else:
                walk_initializer(text, vpos, None, 0, layouts, out, depth + 1)
            continue
        got = value_ident(vtext)
        if got is None:
            continue
        ident, amp = got
        if rank > 0 or (not fname and not chain):
            out.append(InitHit(None, ident, amp, None, vpos, depth, rank > 0))
        else:
            out.append(InitHit(fname, ident, amp, owner, vpos, depth, False))


# -- configuration-off regions ---------------------------------------------------------------
_PP_LINE_RE = re.compile(r"^[ \t]*#[ \t]*(if|ifdef|ifndef|elif|else|endif)\b(.*)$")
_CFG_ATOM = (r"(?:defined\s*\(?\s*CONFIG_\w+\s*\)?|"
             r"(?:IS_ENABLED|IS_BUILTIN|IS_REACHABLE|IS_MODULE)\s*\(\s*CONFIG_\w+\s*\))")
_CFG_IF_RE = re.compile(rf"^\s*(!?)\s*{_CFG_ATOM}\s*$")


def config_off_lines(masked: str) -> dict[int, str]:
    """{1-based line: "!CONFIG_X"} for lines that compile only when a single
    Kconfig option is OFF."""
    out: dict[int, str] = {}
    stack: list[list] = []         # [first_kw, cond, branch_kw]
    label: str | None = None
    for i, ln in enumerate(masked.split("\n")):
        m = _PP_LINE_RE.match(ln) if "#" in ln else None
        if not m:
            if label:
                out[i + 1] = label
            continue
        kw, cond = m.group(1), m.group(2).strip()
        if kw in ("if", "ifdef", "ifndef"):
            stack.append([kw, cond, kw])
        elif kw in ("elif", "else") and stack:
            stack[-1][2] = kw
        elif kw == "endif" and stack:
            stack.pop()
        label = _off_label(stack)
    return out


def _off_label(stack: list[list]) -> str | None:
    for first, cond, branch in reversed(stack):
        opt = re.search(r"CONFIG_\w+", cond)
        if not opt:
            continue
        neg = None
        if first == "ifdef" and re.fullmatch(r"CONFIG_\w+", cond):
            neg = branch == "else"
        elif first == "ifndef" and re.fullmatch(r"CONFIG_\w+", cond):
            neg = branch == "ifndef"
        elif first == "if":
            cm = _CFG_IF_RE.match(cond)
            if cm and branch in ("if", "else"):
                neg = (branch == "if") == bool(cm.group(1))
        if neg:
            return "!" + opt.group(0)
    return None
