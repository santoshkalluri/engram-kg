"""Solidity state variables: where they are declared and which code writes them.

Two jobs, both on comment/string-masked source:

  declarations(body)   every state variable of a contract body, including
                       `mapping(...)` ones and the ones that follow a struct,
                       modifier or function block
  access(sig, body)    for one function / modifier: which names it writes and
                       how sure that is, which it only reads, and whether it
                       hands out a storage reference

A write is reported for ANY non-local name (the extractor cannot know the
state variables of a base contract in another file): the linker keeps only
the names that resolve to a state variable through the inheritance chain.

`how` of a write:
  direct  `v = x`, `v[k] += x`, `v.f = x`, `v++`, `delete v[k]`, `v.push(x)`,
          `(a, v) = f()`, `sstore(v.slot, x)`
  alias   through a storage pointer (`T storage p = v[k]; p.f = x`) or a
          function that returns one (`_pos(k).f = x`)
  slot    `v.slot` used in assembly for anything but a plain sload
  call    handed to other code that can write it: `v.add(x)` (library call
          on the variable), `_update(v[k])` (passed by reference)
`alias` and `call` only mean something for reference types (mapping, array,
struct): the linker drops them for value types.
"""

from __future__ import annotations

import re

_IDENT = r"[A-Za-z_$][A-Za-z0-9_$]*"
_ID_RE = re.compile(_IDENT)
_WS = " \t\r\n"

_NOT_STATE = {"event", "modifier", "function", "constructor", "fallback", "receive",
              "using", "struct", "enum", "type", "error", "import", "pragma",
              "contract", "interface", "library", "abstract"}
_DECL_WORDS = {"public", "private", "internal", "external", "constant", "immutable",
               "transient", "override"}
_DECL_WORD_RE = re.compile(
    r"\boverride\b(?:\s*\([^)]*\))?|\b(?:public|private|internal|external|constant|"
    r"immutable|transient)\b")

# words that can stand before an identifier without declaring it
_KW = {
    "return", "delete", "emit", "new", "else", "revert", "throw", "do", "in", "is",
    "returns", "try", "catch", "unchecked", "assembly", "let", "if", "for", "while",
    "break", "continue", "import", "using", "pragma", "function", "modifier", "event",
    "struct", "enum", "contract", "interface", "library", "mapping", "memory",
    "storage", "calldata", "payable", "public", "private", "internal", "external",
    "view", "pure", "virtual", "override", "constant", "immutable", "indexed",
    "anonymous", "abstract", "true", "false", "this", "super", "type",
    "switch", "case", "default", "transient", "wei", "gwei", "ether", "seconds",
    "minutes", "hours", "days", "weeks", "msg", "block", "tx", "abi", "now", "_",
}
# `f(v)` with these never lets f write v
_PURE_CALLS = {
    "require", "assert", "revert", "keccak256", "sha256", "ripemd160", "ecrecover",
    "addmod", "mulmod", "blockhash", "blobhash", "gasleft", "type", "if", "while",
    "for", "return", "encode", "encodePacked", "encodeWithSelector",
    "encodeWithSignature", "encodeCall", "decode", "sload", "mload", "address",
    "payable", "string", "bytes", "bool", "catch", "returns",
}
_ELEMENTARY_RE = re.compile(r"^(?:u?int\d*|bytes\d*|u?fixed\w*)$")

_LOCAL_RE = re.compile(
    rf"(?<![.\w$])({_IDENT}(?:\s*\.\s*{_IDENT})*)((?:\s*\[[^\]]*\])*)\s+"
    rf"((?:(?:memory|storage|calldata|payable)\s+)*)({_IDENT})\s*(?=[=;,)])")
_MAP_LOCAL_RE = re.compile(
    rf"\)\s*((?:(?:storage|memory|calldata)\s+)+)({_IDENT})\s*(?=[=;,)])")
_ROOT_RE = re.compile(rf"(?<![.\w$])({_IDENT})")
_COMPOUND_RE = re.compile(r"(?:\+|-|\*|/|%|\||&|\^|<<|>>>?)=(?!=)")
_BIND_RE = re.compile(rf"(?<![.\w$])({_IDENT})\s*=(?![=>])([^;]*);")
_RETURN_RE = re.compile(r"(?<![.\w$])return\b([^;]*);")
_TUPLE_ASSIGN_RE = re.compile(r"(?<![\w$)\]])\(([\w$\s,]+)\)\s*=(?![=>])([^;]*);")
_TUPLE_BIND_RE = re.compile(r"\(([^()]*\bstorage\b[^()]*)\)\s*=(?![=>])([^;]*);")
_RETURNS_RE = re.compile(r"\breturns\s*\(")

_RANK = {"direct": 4, "alias": 3, "slot": 2, "call": 1}


def _skip(b: str, i: int) -> int:
    n = len(b)
    while i < n and b[i] in _WS:
        i += 1
    return i


def _back(b: str, i: int) -> int:
    """Index of the last non-space character before position i, or -1."""
    i -= 1
    while i >= 0 and b[i] in _WS:
        i -= 1
    return i


def _close(b: str, i: int, o: str, c: str) -> int:
    depth = 0
    for k in range(i, len(b)):
        if b[k] == o:
            depth += 1
        elif b[k] == c:
            depth -= 1
            if depth == 0:
                return k
    return -1


def _word_before(b: str, i: int) -> str:
    """Identifier that ends at index i (inclusive), or ''."""
    if i < 0 or not (b[i].isalnum() or b[i] in "_$"):
        return ""
    j = i
    while j >= 0 and (b[j].isalnum() or b[j] in "_$"):
        j -= 1
    return b[j + 1:i + 1]


# -- declarations -------------------------------------------------------------------

def _statements(body: str) -> list[tuple[int, int]]:
    """Top-level statements of a contract body: each ends at a `;` outside all
    brackets, or at the `}` that closes a top-level block (a function, a
    struct: these have no `;`)."""
    out: list[tuple[int, int]] = []
    lo = i = par = 0
    n = len(body)
    while i < n:
        ch = body[i]
        if ch in "([":
            par += 1
        elif ch in ")]":
            par = max(0, par - 1)
        elif ch == "{":
            end = _close(body, i, "{", "}")
            if end < 0:
                break
            if par == 0 and not body[lo:i].lstrip().startswith("using"):
                out.append((lo, end + 1))         # `using {add} for T;` goes on to its `;`
                lo = end + 1
            i = end + 1
            continue
        elif ch == ";" and par == 0:
            out.append((lo, i + 1))
            lo = i + 1
        i += 1
    return out


def clean_type(text: str) -> str:
    return re.sub(r"\s+", " ", _DECL_WORD_RE.sub(" ", text)).strip()


def declarations(body: str) -> list[dict]:
    """State variables declared in a (masked) contract body. Offsets are
    relative to `body`."""
    out: list[dict] = []
    for lo, hi in _statements(body):
        s = body[lo:hi]
        lead = len(s) - len(s.lstrip())
        t = s.strip()
        if not t.endswith(";"):
            continue                              # a block: function, struct, ...
        t = t[:-1]
        first = _ID_RE.match(t)
        if not first:
            continue
        if first.group(0) in _NOT_STATE and not re.match(r"function\s*\(", t):
            continue                              # `function (uint) external cb;` IS state
        depth, cut = 0, len(t)
        for i, ch in enumerate(t):
            if ch in "([{":
                depth += 1
            elif ch in ")]}":
                depth -= 1
            elif ch == "=" and depth == 0:
                cut = i                           # the first one is the initializer
                break                             # (`=>` of a mapping sits inside parens)
        head = t[:cut].rstrip()
        m = re.search(rf"({_IDENT})$", head)
        if not m:
            continue
        name = m.group(1)
        if (name in _DECL_WORDS or name in _NOT_STATE or name in _KW) \
                and name not in ("error", "transient", "type", "from", "leave", "default"):
            continue                              # `uint256 public;` is not `type name;`
        before = head[:m.start()]
        if not before.strip() or not before[-1:].isspace() and before[-1:] not in ")]":
            continue                              # `a.b;` is not `type name;`
        words = set(re.findall(r"\b[a-z]+\b", re.sub(r"\([^()]*\)", " ", before)))
        decl_type = clean_type(before)
        if not decl_type:
            continue
        out.append({
            "name": name,
            "type": "mapping" if decl_type.startswith("mapping") else decl_type,
            "decl_type": decl_type,
            "start": lo + lead + first.start(),
            "name_pos": lo + lead + m.start(),
            "end": hi - 1,
            "constant": "constant" in words,
            "immutable": "immutable" in words,
            "visibility": next((w for w in ("public", "private", "internal")
                                if w in words), None),
        })
    return out


# -- access -------------------------------------------------------------------------

def _block_end(body: str, pos: int) -> int:
    """End of the `{...}` block that encloses position pos."""
    depth = 0
    for k in range(pos - 1, -1, -1):
        if body[k] == "}":
            depth += 1
        elif body[k] == "{":
            if depth == 0:
                e = _close(body, k, "{", "}")
                return len(body) if e < 0 else e
            depth -= 1
    return len(body)


def _scope_end(body: str, pos: int) -> int:
    """Where a local declared at pos stops being visible. Declared inside
    parentheses (`for (uint i; ...)`, `try f() returns (uint v)`, `catch
    Error(string memory why)`): the block or statement after them. Otherwise
    the end of the enclosing block."""
    depth = 0
    for k in range(pos - 1, -1, -1):
        ch = body[k]
        if ch == ")":
            depth += 1
        elif ch == "(":
            if depth == 0:
                close = _close(body, k, "(", ")")
                if close < 0:
                    break
                a = _skip(body, close + 1)
                while body.startswith("returns", a):      # try f() returns (...) {
                    a = _skip(body, a + 7)
                    if a < len(body) and body[a] == "(":
                        e = _close(body, a, "(", ")")
                        a = _skip(body, e + 1) if e >= 0 else len(body)
                if a < len(body) and body[a] == "{":
                    e = _close(body, a, "{", "}")
                    return len(body) if e < 0 else e
                if a < len(body) and body[a] == "=":
                    break                         # `(T a, T b) = f();` lives in the block
                e = body.find(";", a)
                return len(body) if e < 0 else e
            depth -= 1
        elif ch in "{};" and depth == 0:
            break
    return _block_end(body, pos)


def _locals(sig: str, body: str) -> tuple[dict[str, list[tuple[int, int]]], set[str]]:
    """({local name: [(from, to)] offsets into body where it is in scope},
    the names declared `storage`). A parameter is in scope everywhere; a
    local from its declaration to the end of its block, so `owner = x;`
    BEFORE an inner `address owner = ...;` still writes the state variable."""
    scopes: dict[str, list[tuple[int, int]]] = {}
    storage: set[str] = set()
    for text, whole in ((sig, True), (body, False)):
        found = []
        for m in _LOCAL_RE.finditer(text):
            head = re.split(r"[\s.]", m.group(1))[0]
            if head in _KW or m.group(4) in _KW:
                continue
            found.append((m.group(4), m.start(4), "storage" in m.group(3)))
        for m in _MAP_LOCAL_RE.finditer(text):
            if m.group(2) not in _KW:
                found.append((m.group(2), m.start(2), "storage" in m.group(1)))
        for name, pos, is_storage in found:
            scopes.setdefault(name, []).append(
                (0, len(body)) if whole else (pos, _scope_end(body, pos)))
            if is_storage:
                storage.add(name)
    return scopes, storage


def _roots(expr: str) -> set[str]:
    """Names an expression may take a storage reference from: every identifier
    that is not a member (`.x`) and not inside an index `[...]`."""
    out: set[str] = set()
    depth = 0
    i, n = 0, len(expr)
    while i < n:
        ch = expr[i]
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth = max(0, depth - 1)
        elif depth == 0 and (ch.isalpha() or ch in "_$"):
            m = _ID_RE.match(expr, i)
            if _back(expr, i) < 0 or expr[_back(expr, i)] != ".":
                if m.group(0) not in _KW:
                    out.add(m.group(0))
            i = m.end()
            continue
        elif depth > 0 and (ch.isalnum() or ch in "_$"):
            m = _ID_RE.match(expr, i)
            if m:
                i = m.end()
                continue
        i += 1
    return out


def _chain(b: str, i: int) -> tuple[int, list[str], int, bool, str | None, str | None, int]:
    """Follow what hangs off a root name ending at i: `(args)` right after it
    (the root is a call), then `[...]`, `.member` and `.method(...)` hops.
    -> (end, methods called on the way, hops, root_is_call, last member,
        first member right after the root, hops after the last method)."""
    n = len(b)
    methods: list[str] = []
    last = first = None
    hops = tail = 0
    called = False
    k = _skip(b, i)
    if k < n and b[k] == "(":
        e = _close(b, k, "(", ")")
        if e < 0:
            return i, [], 0, False, None, None, 0
        i = e + 1
        called = True
    while True:
        k = _skip(b, i)
        if k < n and b[k] == "[":
            e = _close(b, k, "[", "]")
            if e < 0:
                break
            i = e + 1
            hops += 1
            tail += 1
            continue
        if k < n and b[k] == ".":
            mm = _ID_RE.match(b, _skip(b, k + 1))
            if not mm:
                break
            a = _skip(b, mm.end())
            if a < n and b[a] == "{":             # `.call{value: 1}(...)`
                e = _close(b, a, "{", "}")
                a = _skip(b, e + 1) if e >= 0 else n
                if not (a < n and b[a] == "("):
                    break
            if a < n and b[a] == "(":
                e = _close(b, a, "(", ")")
                if e < 0:
                    break
                methods.append(mm.group(0))
                i = e + 1
                tail = 0
                continue
            if hops == 0 and not methods and not called:
                first = mm.group(0)
            i = mm.end()
            hops += 1
            tail += 1
            last = mm.group(0)
            continue
        break
    return i, methods, hops, called, last, first, tail


def _enclosing_open(b: str, i: int) -> int:
    """The `(` that encloses position i, or -1. The braces of a named-argument
    call `f({a: x})` are looked through."""
    depth = 0
    for k in range(i - 1, -1, -1):
        ch = b[k]
        if ch == ")":
            depth += 1
        elif ch == "(":
            if depth == 0:
                return k
            depth -= 1
        elif ch == "{" and depth == 0:
            q = _back(b, k)
            if q >= 0 and b[q] == "(":
                continue                          # f({ ... })
            return -1
        elif ch in ";}" and depth == 0:
            return -1
    return -1


def _is_write_op(b: str, k: int) -> bool:
    if b[k:k + 2] in ("++", "--"):
        return True
    if b[k:k + 1] == "=" and b[k + 1:k + 2] not in ("=", ">"):
        return True
    return bool(_COMPOUND_RE.match(b, k))


def _classify(b: str, s: int, e: int) -> dict:
    """How the name at b[s:e] is used.
    -> {"kind": 'direct' | 'assign' | 'slot' | 'call' | None (a read),
        "hops", "called" (the root is a call), "vias" (callees it is handed
        to), "ref" (written through a reference a call returned), "first"}"""
    end, methods, hops, called, last, first, tail = _chain(b, e)
    out = {"kind": None, "hops": hops, "called": called, "vias": list(methods),
           "ref": bool(methods), "first": first}
    k = _skip(b, end)
    p = _back(b, s)
    prev = b[p] if p >= 0 else ""
    nxt = b[k:k + 1]

    def kind(value: str, via: str | None = None) -> dict:
        out["kind"] = value
        if via:
            out["vias"] = [via]
        return out

    if not methods and last in ("slot", "offset"):
        if prev == "(":
            fn = _word_before(b, _back(b, p))
            if fn == "sstore":
                return kind("direct")
            if fn == "sload":
                return out
        return kind("slot", "assembly")
    if b[k:k + 2] in ("++", "--") or _COMPOUND_RE.match(b, k):
        return kind("direct")
    if b[k:k + 1] == "=" and b[k + 1:k + 2] not in ("=", ">"):
        return kind("assign")
    if methods and methods[-1] in ("push", "pop") and tail == 0:
        out["ref"] = len(methods) > 1
        return kind("direct")
    if p >= 1 and b[p - 1:p + 1] in ("++", "--"):
        return kind("direct")
    if _word_before(b, p) == "delete":
        return kind("direct")
    while prev == "(" and nxt == ")":             # `delete (v);`  `(v)++;`  `f((v))`
        o, c = p, k
        q = _back(b, o)
        if _is_write_op(b, _skip(b, c + 1)) or _word_before(b, q) == "delete" \
                or (q >= 1 and b[q - 1:q + 1] in ("++", "--")):
            return kind("direct")
        if q < 0 or b[q] not in "(,":
            break                                 # `f(v)`: handled as an argument below
        s, k = o, _skip(b, c + 1)                 # the parentheses are just grouping
        p, prev, nxt = q, b[q], b[k:k + 1]
    if methods:
        return kind("call")
    if nxt in (",", ")", ":", "}") and prev in ("(", ",", ":", "?"):
        o = _enclosing_open(b, s)
        if o >= 0:
            c = _close(b, o, "(", ")")
            q = _back(b, o)
            before = b[q] if q >= 0 else ";"
            a = _skip(b, c + 1) if c >= 0 else len(b)
            while c >= 0 and before in "(," and b[a:a + 1] in (",", ")"):
                outer = _enclosing_open(b, o)     # ((a, v), x) = ...: the outer tuple
                if outer < 0:
                    break
                o = outer
                c = _close(b, o, "(", ")")
                q = _back(b, o)
                before = b[q] if q >= 0 else ";"
                a = _skip(b, c + 1) if c >= 0 else len(b)
            fn = _word_before(b, q)
            if (before in ";{})" or fn in ("else", "do")) and prev in ("(", ",") \
                    and b[a:a + 1] == "=" and b[a + 1:a + 2] != "=" \
                    and (before != ")" or fn not in _KW):
                return kind("direct")             # (a, v) = f();  if (c) (a, v) = f();
            if before == "}":                      # f{value: 1}(v)
                ob = b.rfind("{", 0, q)
                fn = _word_before(b, _back(b, ob)) if ob >= 0 else ""
            if fn and fn not in _PURE_CALLS and not _ELEMENTARY_RE.match(fn) \
                    and fn not in ("else", "do"):
                w = _back(b, q - len(fn) + 1)
                if _word_before(b, w) not in ("emit", "new", "revert", "error"):
                    return kind("call", fn)
    return out


def access(sig: str, body: str) -> dict:
    """What one function / modifier does to non-local names.

    sig   masked parameter list and `returns (...)` list, as one string
    body  masked body including its braces

    -> {"writes": {name: {"how", "pos", "via"[, "vias"]}}, "reads": {name: pos},
        "qualified": [(contract, name, pos)],      `Base.total = x`
        "returns_storage": [names] | None}
    A name only ever handed to other code (`how` = call) lists every callee
    in "vias": [(callee, pos)].
    Positions are offsets into `body`.
    """
    scopes, storage = _locals(sig, body)

    def local(name: str, pos: int) -> bool:
        return any(lo <= pos <= hi for lo, hi in scopes.get(name, ()))

    alias: dict[str, set[str]] = {}
    for m in _BIND_RE.finditer(body):
        if m.group(1) in storage:
            alias.setdefault(m.group(1), set()).update(_roots(m.group(2)))
    for m in _TUPLE_BIND_RE.finditer(body):       # (Pos storage p, ) = _two(a);
        for lm in _LOCAL_RE.finditer("(" + m.group(1) + ")"):
            if "storage" in lm.group(3):
                alias.setdefault(lm.group(4), set()).update(_roots(m.group(2)))

    for m in _TUPLE_ASSIGN_RE.finditer(body):     # (p, q) = (positions[1], positions[2]);
        targets = [t.strip() for t in m.group(1).split(",")]
        if any(t in storage for t in targets):
            for t in targets:
                if t in storage:
                    alias.setdefault(t, set()).update(_roots(m.group(2)))

    def resolve(roots: set[str], depth: int = 0) -> set[str]:
        out: set[str] = set()
        for r in roots:
            if r in alias and depth < 6:
                out |= resolve(alias[r] - {r}, depth + 1)
            elif not any(lo == 0 and hi == len(body) for lo, hi in scopes.get(r, ())):
                # a parameter is a local everywhere; a name that is local only
                # inside some block may be the state variable here
                out.add(r)
        return out

    writes: dict[str, dict] = {}
    reads: dict[str, int] = {}
    qualified: dict[tuple[str, str], int] = {}
    calls: dict[str, dict[str, int]] = {}         # name -> {callee handed the name: pos}

    def note(name: str, how: str, pos: int, via: str | None) -> None:
        if how == "call":
            calls.setdefault(name, {}).setdefault(via or "", pos)
        cur = writes.get(name)
        if cur is None or _RANK[how] > _RANK[cur["how"]]:
            writes[name] = {"how": how, "pos": pos if cur is None else min(pos, cur["pos"]),
                            "via": via}
        elif pos < cur["pos"]:
            cur["pos"] = pos

    for m in _ROOT_RE.finditer(body):
        name = m.group(1)
        if name in _KW or name[0].isdigit():
            continue
        is_local = local(name, m.start())
        is_alias = is_local and name in alias
        if is_local and not is_alias:
            continue
        p = _back(body, m.start())
        if p >= 0 and body[p] in "{," and body[_skip(body, m.end()):][:1] == ":" \
                and body[_skip(body, m.end()):][:2] != ":=":
            continue                              # `{value: x}` / `S({field: x})` label
        use = _classify(body, m.start(), m.end())
        kind, vias = use["kind"], use["vias"]
        written = kind in ("direct", "assign")
        if is_alias:
            if kind is None or (kind == "assign" and use["hops"] == 0 and not use["ref"]):
                continue                          # a read, or the pointer is re-aimed
            for target in resolve({name}):
                if written:
                    note(target, "alias", m.start(), name)
                else:
                    for via in vias or [name]:
                        note(target, "call", m.start(), via)
            continue
        if not use["called"] and not written:
            reads.setdefault(name, m.start())     # `v.f()`, `g(v)`, `v.slot` read it too
        if kind is None:
            continue
        if use["called"] and name in ("bytes", "string"):
            if written or kind == "call":         # `bytes(name)[0] = x`: writes `name`
                o = _skip(body, m.end())
                c = _close(body, o, "(", ")")
                for target in resolve(_roots(body[o + 1:c if c >= 0 else o + 1])):
                    note(target, "direct" if written else "call", m.start(),
                         vias[0] if vias else None)
            continue
        if use["called"]:
            # `_pos(k).debt = x` / `_pool(id).update(5)`: through what it returns
            if written:
                note(name, "alias", m.start(), "returned reference")
            elif kind == "call":
                for via in vias:
                    note(name, "call", m.start(), via)
            continue
        if written:
            note(name, "alias" if use["ref"] else "direct", m.start(), None)
            if use["first"] and not use["ref"]:
                qualified.setdefault((name, use["first"]), m.start())   # `Base.total = x`
        elif kind == "call":
            for via in vias:
                note(name, "call", m.start(), via)
        else:
            note(name, kind, m.start(), vias[0] if vias else None)

    returns_storage = None
    rm = _RETURNS_RE.search(sig)
    if rm:
        close = _close(sig, rm.end() - 1, "(", ")")
        ret = sig[rm.end():close if close >= 0 else len(sig)]
        if re.search(r"\bstorage\b", ret):
            roots: set[str] = set()
            for m in _RETURN_RE.finditer(body):
                roots |= _roots(m.group(1))
            for m in _LOCAL_RE.finditer("(" + ret + ")"):
                if "storage" in m.group(3):
                    roots.add(m.group(4))         # named storage return variable
            for m in _MAP_LOCAL_RE.finditer("(" + ret + ")"):
                roots.add(m.group(2))
            returns_storage = sorted(resolve(roots))
    for name, w in writes.items():
        if w["how"] == "call":                    # every callee is its own question
            w["vias"] = sorted(calls[name].items(), key=lambda kv: kv[1])
    return {"writes": writes, "reads": reads, "returns_storage": returns_storage,
            "qualified": sorted((c, n, pos) for (c, n), pos in qualified.items())}
