"""First-class C extractor.

This is intentionally conservative: declarations, definitions, includes,
macros, structs/enums/unions, obvious call expressions, and function-pointer
dispatch candidates. It does not attempt full C type analysis. Ambiguous
pointer dispatch is surfaced as AMBIGUOUS by the linker instead of hidden.
"""

from __future__ import annotations

import bisect
import re
from collections import defaultdict

from ..ids import node_key
from ..store import EdgeRec, NodeRec
from . import c_pp
from .base import Extraction, RawCall, RawImport, RawLink, RawRef, make_chunks

_IDENT = r"[A-Za-z_][A-Za-z0-9_]*"
# `^[ \t]*`, never `^\s*`: `\s` crosses newlines, and a big blanked comment
# block then costs O(lines^2) (bpf.h: 38 s)
_INCLUDE_RE = re.compile(r'^[ \t]*#\s*include\s*[<"]([^>"]+)[>"]', re.MULTILINE)
_MACRO_RE = re.compile(rf"^[ \t]*#\s*define\s+({_IDENT})(\s*\([^)]*\))?", re.MULTILINE)
_STRUCT_RE = re.compile(rf"^[ \t]*(?:typedef\s+)?(struct|enum|union|class)\s+({_IDENT})\b", re.MULTILINE)
_CPP_METHOD_RE = re.compile(
    rf"^[ \t]*(?:[\w<>,:*&~ \t]+?[\s*&])?((?:{_IDENT}::)+)(~?{_IDENT})\s*\(([^;{{}}]*)\)"
    rf"\s*(?:const\s*)?(?:noexcept\s*)?(?:override\s*)?(?:final\s*)?(?::[^{{;]*)?\{{",
    re.MULTILINE)
_FUNC_RE = re.compile(
    rf"^[ \t]*((?:(?:static|extern|inline|const|volatile|unsigned|signed|long|short)\s+)*"
    rf"(?:(?:struct|enum|union)\s+{_IDENT}|{_IDENT})[\w\s\*]*?)"
    rf"(?:\s*\*+\s*|\s+)({_IDENT})\s*\(([^;{{}}]*)\)\s*"
    # trailing attributes: `) __malloc __alloc_size(1);` `) const noexcept {`
    rf"(?:(?:__\w+|const|override|final|noexcept|throw)\s*(?:\([^;{{}}()]*\))?\s*)*"
    rf"([;{{])",
    re.MULTILINE,
)
# attribute macros that take arguments sit between the return type and the
# name (`static inline __alloc_size(1) void *kmalloc_noprof(...)`); they are
# blanked (same length, positions kept) before definitions are matched
_ATTR_RE = re.compile(
    r"\b__attribute__\s*\(\((?:[^()]|\([^()]*\))*\)\)"
    r"|\b__declspec\s*\([^()]*\)"
    r"|\b(?:__alloc_size|__realloc_size|__printf|__scanf|__section|__aligned|"
    r"__malloc|__cleanup|__counted_by|__must_hold|__acquires|__releases|"
    r"__diagnose_as|__assume_aligned|__nonnull|__format)\s*\((?:[^()]|\([^()]*\))*\)")
_SYSCALL_RE = re.compile(rf"^[ \t]*(?:COMPAT_)?SYSCALL_DEFINE(\d)\s*\(\s*({_IDENT})", re.MULTILINE)
# file-scope macros that make a function reachable from outside the file
_ENTRY_MACROS = re.compile(
    r"^(?:module_init|module_exit|\w*_initcall(?:_sync)?|__initcall|__exitcall|"
    r"EXPORT_SYMBOL\w*|EXPORT_TRACEPOINT_SYMBOL\w*|__setup|early_param|"
    r"late_initcall|core_param|module_param_call)$")
_PP_RE = re.compile(r"^[ \t]*#[ \t]*(if|ifdef|ifndef|elif|else|endif)\b(.*)$")
_MACRO_NAME_RE = re.compile(r"[A-Z][A-Z0-9_]*[A-Z0-9]")   # DECLARE_WORK, BPF_CALL_2
_STORAGE_WORDS = {"static", "extern", "inline", "const", "volatile", "register", "noinline",
                  "notrace", "asmlinkage"}
_LOCAL_DECL_RE = re.compile(
    r"(?:^|[;{}])\s*(?:(?:const|static|volatile|struct|union|enum|unsigned|signed)\s+)*"
    r"([A-Za-z_]\w*)\s*\**\s+\**\s*([A-Za-z_]\w*)\s*(?==|;|\[|,)", re.MULTILINE)
_GEN_DEF_RE = re.compile(rf"^[ \t]*([A-Z][A-Z0-9_]*[A-Z0-9])\s*\(\s*({_IDENT})\s*[,)]", re.MULTILINE)
_LOCAL_FP_RE = re.compile(rf"\(\s*\*\s*({_IDENT})\s*\)\s*\(")
_NOT_A_TYPE = {"return", "else", "goto", "case", "do", "sizeof", "typedef"}
_CALL_RE = re.compile(rf"\b({_IDENT})\s*\(")
_SUBSCRIPT_CALL_RE = re.compile(rf"\b{_IDENT}\s*\[[^\]]+\]\s*\(")
_INIT_RE = re.compile(r"=\s*\{")
# `.field = [&]ident` followed by `,` or `}`: a designated initializer slot
_DESIG_RE = re.compile(rf"\.\s*({_IDENT})\s*=\s*(&?)\s*({_IDENT})\s*(?=[,}}])")
# positional element `{ a, &b, c }` (not a designator value: no preceding '=')
_POSITIONAL_RE = re.compile(rf"[{{,]\s*(&?)\s*({_IDENT})\s*(?=[,}}])")
# `x->field = [&]ident;` / `x.field = ident;`
_MEMBER_ASSIGN_RE = re.compile(rf"(?:->|\.)\s*({_IDENT})\s*=\s*(&?)\s*({_IDENT})\s*;")
# calls through a member: `ops->change(` `x.cb(` `(*ops->change)(`
_MEMBER_CALL_RE = re.compile(rf"(?:->|\.)\s*({_IDENT})\s*\)?\s*\(")
_PREV_HOP_RE = re.compile(rf"(?:->|\.)\s*({_IDENT})\s*$")
# the whole receiver chain before `->field(`: `q->ops`, `tp`, `x.priv->ops`
_CHAIN_RE = re.compile(rf"({_IDENT}(?:\s*(?:->|\.)\s*{_IDENT})*)\s*$")
# `struct Qdisc *q` / `const struct tcf_proto_ops *ops` / `struct foo bar` (params + locals)
# `struct T *v` / `struct T v`: the type and the name are separate words
# (never `struct net_devic e` out of `struct net_device;`)
_STRUCT_VAR_RE = re.compile(
    rf"\bstruct\s+({_IDENT})(?:\s*\*+\s*|\s+)(?:const\s+)?({_IDENT})\b\s*(?=[,;=)\[])")
# `item_t *e` / `other_t v`: a variable of a (possibly typedef'd struct) type;
# the linker resolves the typedef, anything else stays untyped
_TD_VAR_RE = re.compile(
    rf"(?<![\w.>])({_IDENT})(?:\s*\*+\s*|\s+)(?:const\s+)?({_IDENT})\b\s*(?=[,;=)\[])")
_TD_VAR_SKIP = {"return", "else", "goto", "case", "sizeof", "typeof", "struct", "union",
                "enum", "const", "static", "volatile", "unsigned", "signed", "inline",
                "extern", "register", "do", "if", "while", "for", "switch", "typedef",
                "__typeof__", "default", "break", "continue"}
class _VarTypes(dict):
    """Declared types of a function's parameters/locals: `struct T` ones at
    once; `typedef_t *v` ones (as "~typedef_t") only when first needed."""

    def __init__(self, text: str):
        super().__init__((vm.group(2), vm.group(1)) for vm in _STRUCT_VAR_RE.finditer(text))
        self._text = text
        self._td = False

    def _scan(self) -> None:
        self._td = True
        for tm in _TD_VAR_RE.finditer(self._text):
            if (not dict.__contains__(self, tm.group(2)) and tm.group(1) not in _TD_VAR_SKIP
                    and tm.group(1) not in _PRIMITIVES and tm.group(2) not in _TD_VAR_SKIP):
                dict.__setitem__(self, tm.group(2), "~" + tm.group(1))

    def __contains__(self, k) -> bool:
        if dict.__contains__(self, k):
            return True
        if not self._td:
            self._scan()
            return dict.__contains__(self, k)
        return False

    def __getitem__(self, k):
        if not dict.__contains__(self, k) and not self._td:
            self._scan()
        return dict.__getitem__(self, k)


_TYPEDEF_RE = re.compile(
    rf"^[ \t]*typedef\s+(?:const\s+)?(?:struct|union)\s+({_IDENT})\s*\**\s*({_IDENT})\s*;",
    re.MULTILINE)
_TYPEDEF_BODY_RE = re.compile(rf"\btypedef\s+(?:struct|union)\s*({_IDENT})?\s*\{{")
# every call site with its argument list (one level of nested parens), as a
# zero-width lookahead so calls nested inside other calls are scanned too
_CALL_ARGS_RE = re.compile(rf"(?=\b({_IDENT})\s*\(((?:[^()]|\([^()]*\))*)\))")
_ARG_IDENT_RE = re.compile(rf"(&?)\s*({_IDENT})")
# pointer-member declarations inside struct bodies: `const struct foo_ops *ops;`
_MEMBER_DECL_RE = re.compile(
    rf"(?:const\s+)?(?:struct\s+|union\s+)?({_IDENT})\s*\*+\s*(?:const\s+)?({_IDENT})\s*;")
_STRUCT_BODY_RE = re.compile(rf"\b(?:struct|union)\s+({_IDENT})\s*\{{")
_PRIMITIVES = {
    "void", "char", "int", "long", "short", "float", "double", "bool", "u8",
    "u16", "u32", "u64", "s8", "s16", "s32", "s64", "size_t", "ssize_t",
}
# a receiver chain, subscripts allowed: `vcpu->arch.mmu`, `ops[i].cb`, `ctxt`
_CHAIN = rf"{_IDENT}(?:\s*\[[^\[\]]*\])*(?:\s*(?:->|\.)\s*{_IDENT}(?:\s*\[[^\[\]]*\])*)*"
_CHAIN_END_RE = re.compile(rf"(?<!\w)({_CHAIN})\s*$")
# `<chain>->field = [cast] [&]rhs;` where rhs is an identifier or a chain
_ASSIGN_RE = re.compile(
    rf"(?:->|\.)\s*({_IDENT})\s*=\s*(?:\(\s*[^()]*\)\s*)?(&?)\s*({_CHAIN})\s*;")
# local function-pointer variables: `int (*cui)(struct kvm_vcpu *) = <rhs>;`
# and plain `fn = <rhs>;`
_FP_INIT_RE = re.compile(
    rf"\(\s*\*\s*({_IDENT})\s*\)\s*\([^;{{}}]*?\)\s*=\s*(?:\(\s*[^()]*\)\s*)?(&?)\s*({_CHAIN})\s*;")
_VAR_ASSIGN_RE = re.compile(
    rf"(?<![\w.>])({_IDENT})\s*=\s*(?:\(\s*[^()]*\)\s*)?(&?)\s*({_CHAIN})\s*;")
# `wrap(name)(args)`: a call whose callee a macro computes (static_call)
_MACRO_CALLEE_RE = re.compile(rf"(?<![\w.>])({_IDENT})\s*\(\s*({_IDENT})\s*\)\s*\(")
_SUBSCRIPT_NAME_RE = re.compile(rf"(?<![\w.>])({_IDENT})\s*\[[^\]]+\]\s*\(")
# file-scope `[extern|static] struct T [*]name [__attr] (;|=|,|[)`
_GVAR_RE = re.compile(
    rf"^[ \t]*(?:(?:extern|static|const|volatile)\s+)*struct\s+({_IDENT})(?:\s*\*+\s*|\s+)"
    rf"(?:const\s+)?({_IDENT})\b\s*(?:__\w+(?:\([^()]*\))?\s*)*(?:\[[^\]]*\]\s*)*(?=[;=,\[])",
    re.MULTILINE)

# --- indirect-call idioms as DATA ------------------------------------------------
# Static calls (kernel include/linux/static_call.h): a call through a key that
# `static_call_update(KEY, VALUE)` / DEFINE_STATIC_CALL*(KEY, VALUE) points at
# a function or a struct's function-pointer member. Wrappers such as
# `#define kvm_x86_call(func) static_call(kvm_x86_##func)` are recognised from
# their #define, wherever it is in the map (the linker carries a fallback table
# for wrappers whose header was not mapped).
STATIC_CALL_PRIMS = ("static_call", "static_call_cond", "static_call_mod",
                     "static_call_ro", "__static_call")
STATIC_CALL_SETTERS = {          # name -> (key argument, value argument)
    "static_call_update": (0, 1),
    "DEFINE_STATIC_CALL": (0, 1),
    "DEFINE_STATIC_CALL_NULL": (0, 1),
    "DEFINE_STATIC_CALL_RET0": (0, 1),
    "DECLARE_STATIC_CALL": (0, 1),
}
_SCALL_SET_RE = re.compile(r"(?<![\w.>])(" + "|".join(sorted(STATIC_CALL_SETTERS, key=len,
                                                             reverse=True)) + r")\s*\(")
_SCALL_WRAP_RE = re.compile(rf"\s*(?:{'|'.join(STATIC_CALL_PRIMS)})\s*\(\s*([\w#\s]+?)\s*\)\s*")
_NULL_CAST_MEMBER_RE = re.compile(
    rf"\(\s*\(\s*(?:const\s+)?struct\s+({_IDENT})\s*\*\s*\)\s*0\s*\)\s*->\s*({_IDENT})")
_CHAIN_MEMBER_RE = re.compile(rf"(?<![\w.>])({_IDENT})((?:\s*(?:->|\.)\s*{_IDENT})+)")
_VALUE_NOISE = {"NULL", "true", "false", "THIS_MODULE", "nullptr"}
_DECL_NOISE = {
    "static", "const", "volatile", "extern", "struct", "union", "enum",
    "register", "unsigned", "signed", "inline", "typedef",
}
_SKIP_CALLS = {
    "if", "for", "while", "switch", "return", "sizeof", "alignof", "case",
    "do", "else", "typedef", "struct", "enum", "union",
    # keywords / compiler syntax that look like calls: `asm volatile(...)`,
    # `typeof(x)`, `__attribute__((...))`, `_Static_assert(...)`
    "asm", "__asm__", "__asm", "volatile", "__volatile__", "goto", "typeof",
    "__typeof__", "__typeof", "__attribute__", "__attribute", "_Static_assert",
    "static_assert", "_Alignof", "__alignof__", "_Generic", "__extension__",
    "inline", "__inline", "__inline__",           # `asm inline(...)`
}


def _candidates(rx: re.Pattern, text: str, found: list):
    """`rx.finditer`, except that a REJECTED match (nothing appended to
    `found`) does not swallow its text: scanning resumes on its next line.
    `asm inline(...)` on a macro line otherwise eats the `static int w(..)`
    after it — the parameter group may run across lines up to the `{`."""
    pos = 0
    while True:
        m = rx.search(text, pos)
        if m is None:
            return
        n = len(found)
        yield m
        if len(found) > n:
            pos = m.end()
        else:
            nl = text.find("\n", m.start())
            pos = len(text) if nl < 0 else nl + 1


def _doc_start(lines: list[str], line: int, limit: int = 60) -> int:
    """First line of the comment block directly above `line` (1-based), or
    `line` itself: `/** zpool_free() - ... */` documents the function below."""
    above = line - 1
    if above < 1:
        return line
    text = lines[above - 1].strip()
    if text.endswith("*/"):                      # walk up to the line opening it
        for j in range(above, max(0, line - limit) - 1, -1):
            if j >= 1 and "/*" in lines[j - 1]:
                return j
        return line
    if text.startswith("//"):
        j = above
        while j > 1 and line - j < limit and lines[j - 2].strip().startswith("//"):
            j -= 1
        return j
    return line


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
        elif ch == "'" and i > 0 and out[i - 1].isalnum() and nxt.isalnum() \
                and _in_number(out, i):
            i += 1                            # C++14 digit separator: 1'000
        elif ch == "#" and _directive_text(out, i):
            while i < n and out[i] != "\n":  # #warning / #error: free text, not code
                out[i] = " "
                i += 1
        elif ch in ("'", '"'):
            quote = ch
            out[i] = " "
            i += 1
            esc = False
            while i < n:
                c = out[i]
                if c == "\n" and not esc:
                    break                     # literals never span a line: a stray
                                              # `'` in `#if 0` prose ends here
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


def _in_number(out: list[str], i: int) -> bool:
    j = i - 1
    while j >= 0 and (out[j].isalnum() or out[j] in "_'"):
        j -= 1
    return out[j + 1].isdigit()


def _directive_text(out: list[str], i: int) -> bool:
    j = i - 1
    while j >= 0 and out[j] in " \t":
        j -= 1
    if j >= 0 and out[j] != "\n":
        return False
    word = "".join(out[i + 1:i + 12]).lstrip()
    return word.startswith(("warning", "error"))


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


def _paren_end(masked: str, open_pos: int) -> int:
    depth = 0
    for i in range(open_pos, len(masked)):
        if masked[i] == "(":
            depth += 1
        elif masked[i] == ")":
            depth -= 1
            if depth == 0:
                return i
    return -1


def _balance_ifdefs(masked: str) -> str:
    """Brace matching sees one configuration. When the branches of an
    `#if/#else` group open or close a different number of braces (kernel:
    `#ifdef X ... if (a) { #else if (0) { #endif`), every branch but one is
    blanked so the function bodies around it are not swallowed; `#if 0`
    keeps its #else. Groups whose branches each balance on their own (the
    common case, incl. `#else static inline stub() {}`) are left alone.
    Line structure and offsets are preserved."""
    lines = masked.split("\n")
    stack: list[list] = []                 # [cond, [branch start lines], start]
    for i, ln in enumerate(lines):
        m = _PP_RE.match(ln)
        if not m:
            continue
        kw = m.group(1)
        if kw in ("if", "ifdef", "ifndef"):
            stack.append([m.group(2).strip(), [i]])
        elif kw in ("elif", "else") and stack:
            stack[-1][1].append(i)
        elif kw == "endif" and stack:
            cond, starts_ = stack.pop()
            bounds = starts_ + [i]
            branches = [(bounds[k] + 1, bounds[k + 1]) for k in range(len(bounds) - 1)]
            deltas = [sum(l.count("{") - l.count("}") for l in lines[a:b])
                      for a, b in branches]
            # `#if 0` / `#if 1` are decided in the source: the dead branch(es)
            # are blanked (dead code has no callers). `#if 0 / #elif X / #else`
            # keeps every live alternative. Among live alternatives only one is
            # ever compiled: if any leaves braces open/closed, counting more
            # than one corrupts every body after it, so only the first is kept.
            if cond == "0":
                dead = {0}
            elif cond == "1":
                dead = set(range(1, len(branches)))
            else:
                dead = set()
            live = [k for k in range(len(branches)) if k not in dead]
            if len(live) > 1 and any(deltas[k] for k in live):
                dead |= set(live[1:])
            for k in dead:
                a, b = branches[k]
                for j in range(a, b):
                    lines[j] = " " * len(lines[j])
    return "\n".join(lines)


def _macro_body(masked: str, pos: int) -> str:
    """Replacement text of a #define: up to the end of line, following `\\`
    continuations."""
    out = []
    while True:
        nl = masked.find("\n", pos)
        seg = masked[pos:] if nl < 0 else masked[pos:nl]
        out.append(seg)
        if nl < 0 or not seg.rstrip().endswith("\\"):
            return "\n".join(out)
        pos = nl + 1


def _param_names(params: str) -> set[str]:
    """Parameter names: the last identifier of each top-level parameter, or
    the `(*name)` of a function-pointer parameter."""
    out: set[str] = set()
    depth, cur = 0, []
    for ch in params + ",":
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if ch == "," and depth == 0:
            seg = "".join(cur)
            cur = []
            fp = re.search(rf"\(\s*\*\s*({_IDENT})", seg)
            if fp:
                out.add(fp.group(1))
                continue
            ids = [t for t in re.findall(_IDENT, re.sub(r"\[[^\]]*\]", "", seg))
                   if t not in _DECL_NOISE and t != "void"]
            if len(ids) >= 2:
                out.add(ids[-1])
            continue
        cur.append(ch)
    return out


def _arity(params: str) -> int:
    p = params.strip()
    if not p or p == "void":
        return 0
    return len([x for x in p.split(",") if x.strip()])


def _declarator(decl: str) -> tuple[str | None, str | None, bool]:
    """`static struct tcf_proto_ops cls_route4_ops __read_mostly` ->
    ("tcf_proto_ops", "cls_route4_ops", False). Kernel-style `__attr`
    tokens are skipped; a `[` marks an array of structs."""
    is_array = "[" in decl
    fp = re.search(rf"\(\s*\*\s*(?:const\s+)?({_IDENT})", decl)
    if fp:                                    # `int (*const handlers[])(int)`: a pointer table
        return None, fp.group(1), is_array
    d = re.sub(r"\[[^\]]*\]", " ", decl)
    d = re.sub(r"\b__\w+\s*\([^)]*\)", " ", d)          # __aligned(8), __section(x)
    m = re.search(rf"\b(?:struct|union)\s+({_IDENT})", d)
    toks = [t for t in re.findall(_IDENT, d) if t not in _DECL_NOISE]
    if m:
        ti = toks.index(m.group(1)) if m.group(1) in toks else -1
    else:
        ti = next((i for i, t in enumerate(toks) if not t.startswith("__")), -1)
    if ti < 0:
        return None, None, is_array
    after = toks[ti + 1:]
    # `struct foo bar __read_mostly` -> bar; `struct meta_type_ops __meta_type_ops`
    # -> __meta_type_ops (a `__` name is an attribute only when a plain name exists)
    plain = [t for t in after if not t.startswith("__")]
    var = plain[-1] if plain else (after[0] if after else None)
    if var is None:
        return None, None, is_array
    stype = m.group(1) if m else toks[ti]
    if stype == var:
        stype = None
    return stype, var, is_array


def _member_at(body: str, name: str, fnptr: bool, cursor: int) -> int | None:
    """Offset of member `name`'s declarator in a struct body, searching from
    `cursor` (the previous member) first. A declarator is followed by `;` `,`
    `[` `:` `)` `=` or an attribute (`x __aligned(8);`); the bare word is the
    fallback (a member named like a type mention, `struct page *page`, still
    lands on its own declaration line)."""
    if fnptr:
        pats = [rf"\(\s*\*\s*{name}\s*\)", rf"\b{name}\b"]
    else:
        pats = [rf"\b{name}\b(?=\s*(?:[;,\[:)=]|__))", rf"\b{name}\b"]
    for start in (cursor, 0):
        for pat in pats:
            hit = re.compile(pat).search(body, start)
            if hit:
                return hit.start()
    return None


def _member_nodes(ex: Extraction, rel: str, skey: str, sname: str, lay, masked: str,
                  starts: list[int], lines: list[str], seen: set[str]) -> None:
    """One `member` node per field of a struct body, `contains`-linked from
    the struct: "what fields does tcf_proto_ops have" and "where is its
    `.change` slot declared" are then answerable from the map. Members of
    anonymous unions/structs belong to the enclosing named struct, as
    `Layout.flat` presents them. A member that cannot be placed exactly is
    still emitted, at the struct's line, never dropped."""
    if lay is None or lay.span is None:
        return
    kw, ob, cb = lay.span
    body = masked[ob + 1:cb]
    sline = _line_for(starts, kw)
    cursor = 0
    for fld in lay.flat.values():
        key = node_key(rel, f"{sname}.{fld.name}")
        if key in seen:
            continue
        seen.add(key)
        at = _member_at(body, re.escape(fld.name), fld.fnptr, cursor)
        if at is None:
            line = end_line = sline
        else:
            cursor = at + len(fld.name)
            line = _line_for(starts, ob + 1 + at)
            semi = body.find(";", at)
            end_line = _line_for(starts, ob + 1 + semi) if semi >= 0 else line
        ex.nodes.append(NodeRec(key, fld.name, "member", rel, line, max(line, end_line),
                                lines[line - 1].strip()[:180], None,
                                {"struct": sname, "type": fld.ftype, "pointer": fld.pointer,
                                 "fnptr": fld.fnptr, "rank": fld.rank}))
        ex.edges.append(EdgeRec(skey, key, "contains", "EXTRACTED", 1.0, 1.0, rel, line))


def extract(rel: str, text: str, lang: str = "c") -> Extraction:
    ex = Extraction()
    # split on "\n" only: splitlines() also breaks on form feeds, which 22
    # kernel files contain, shifting every line number after them
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    file_key = node_key(rel)
    ex.nodes.append(NodeRec(file_key, rel.rsplit("/", 1)[-1], "module",
                            rel, 1, len(lines)))
    ex.chunks.extend(make_chunks(file_key, rel, lines, 1, len(lines)))

    masked = _balance_ifdefs(_mask_comments_and_strings(text))
    starts = _line_starts(text)
    seen: set[str] = {file_key}
    macros = c_pp.MacroTable(masked)
    layouts = c_pp.struct_layouts(masked)
    config_off = c_pp.config_off_lines(masked)

    for m in _INCLUDE_RE.finditer(text):
        ex.raw_imports.append(RawImport(rel, m.group(1), None, None,
                                        _line_for(starts, m.start())))

    macro_key_at: dict[int, str] = {}          # line of a #define -> its node key
    # a template header (`static int FNAME(walk)(...)` with FNAME defined per
    # `#if PTTYPE ==` branch): each branch's #define is its own node, so an
    # instance links to the definition of ITS branch. Elsewhere config
    # alternatives of a macro stay one node, as before.
    templated = any(len(macros.active(tm.group(1), tm.start())) > 1
                    for tm in _TEMPLATE_DEF_RE.finditer(masked)
                    if tm.group(1) in macros)
    for m in _MACRO_RE.finditer(masked):
        name = m.group(1)
        line = _line_for(starts, m.start())
        key = node_key(rel, name)
        if key in seen and templated:         # another branch's definition: its own node
            key = node_key(rel, f"{name}@{line}")
        seen.add(key)
        macro_key_at[line] = key
        macro_kind = "function-like" if m.group(2) else "object-like"
        ex.nodes.append(NodeRec(key, name, "macro", rel, line, line,
                                lines[line - 1].strip()[:180], None,
                                {"macro": macro_kind}))
        ex.edges.append(EdgeRec(file_key, key, "contains", "EXTRACTED",
                                1.0, 1.0, rel, line))
        # what the expansion calls: `#define kmalloc(...) alloc_hooks(kmalloc_noprof(...))`
        params = set(re.findall(_IDENT, m.group(2) or ""))
        repl = _macro_body(masked, m.end())
        for cm in _CALL_RE.finditer(repl):
            callee = cm.group(1)
            if (callee in params or callee == name or callee in _SKIP_CALLS
                    or callee == "__VA_ARGS__" or repl[:cm.start()].rstrip().endswith(("->", "."))):
                continue
            ex.raw_calls.append(RawCall(key, callee, file=rel, line=line, expands=True))

    for m in _STRUCT_RE.finditer(masked):
        name = m.group(2)
        line = end_line = _line_for(starts, m.start())
        key = node_key(rel, name)
        if key in seen:
            continue
        seen.add(key)
        # a struct/union with a body in this file is placed AT its body (its
        # first one, as struct_layouts keeps), not at the first line that
        # mentions it (`struct X;`, `struct X *f(...)`), and carries members
        lay = layouts.get(name) if m.group(1) in ("struct", "union") else None
        if lay is None or lay.span is None or lay.kind != m.group(1):
            lay = None
        else:
            line = _line_for(starts, lay.span[0])
            end_line = _line_for(starts, lay.span[2])
        ex.nodes.append(NodeRec(key, name, m.group(1), rel, line, end_line,
                                lines[line - 1].strip()[:180], None,
                                {"c_kind": m.group(1)}))
        ex.edges.append(EdgeRec(file_key, key, "contains", "EXTRACTED",
                                1.0, 1.0, rel, line))
        if lay is not None:
            ex.chunks.extend(make_chunks(key, rel, lines, _doc_start(lines, line), end_line))
            _member_nodes(ex, rel, key, name, lay, masked, starts, lines, seen)

    # -- functions: collect every definition/declaration first, then key them
    # so the DEFINITION owns the plain key (a forward declaration
    # `static void f(int);` above the body must not capture local calls)
    found: list[dict] = []
    covered: list[tuple[int, int]] = []
    decl_view = _ATTR_RE.sub(lambda a: " " * len(a.group(0)), masked)
    for m in _candidates(_FUNC_RE, decl_view, found):
        if any(lo < m.start() < hi for lo, hi in covered):
            continue
        # `(*` before the name = a function-pointer variable, not a function;
        # `(*` inside the parameters is just a callback parameter
        if "(*" in decl_view[m.start():m.start(2)] or m.group(2) in _SKIP_CALLS:
            continue
        if m.group(1).split()[0] in _NOT_A_TYPE:
            continue
        is_definition = m.group(4) == "{"
        fname = m.group(2)
        # `(*` right after the name's paren: a function-POINTER declarator
        # (`unsigned char (*read)(...)`), unless it is a body-carrying function
        # that returns a function pointer (`void (*pick(int x))(int) { }`)
        fp_decl = re.match(rf"\s*\*\s*({_IDENT})\s*(\()?", m.group(3))
        if fp_decl:
            if not (is_definition and fp_decl.group(2)):
                continue
            fname = fp_decl.group(1)
        type_words = [w for w in m.group(1).split()
                      if w not in _STORAGE_WORDS and not w.startswith("__")]
        if _MACRO_NAME_RE.fullmatch(fname) and not type_words:
            # `static DECLARE_WORK(w, fn);` / `LIST_HEAD(x);` are macro
            # invocations, not prototypes. `BPF_CALL_2(name, ...) { }` with a
            # body GENERATES a function: index it under its first argument.
            if not is_definition or fname.startswith(("SYSCALL_DEFINE", "COMPAT_SYSCALL_DEFINE")):
                continue
            first = re.match(rf"\s*({_IDENT})\s*(?:,|$)", m.group(3))
            if not first:
                continue
            end_pos = _brace_end(masked, m.end() - 1)
            covered.append((m.start(), end_pos))
            found.append({"name": first.group(1), "start": m.start(), "body": m.end(),
                          "end": end_pos, "definition": True, "arity": -1,
                          "rtype": fname, "static": False, "params": "",
                          "generated_by": fname})
            continue
        end_pos = _brace_end(masked, m.end() - 1) if is_definition else m.end()
        tmpl = _template_names(fname, m.group(3), macros, m.start())
        if tmpl:
            # `static int FNAME(page_fault)(...)` in a template header with
            # `#if PTTYPE == 64 #define FNAME(n) paging64_##n #elif ...`: one
            # function per definition of the naming macro (paging64_page_fault,
            # paging32_page_fault, ept_page_fault), all at these lines
            if is_definition:
                covered.append((m.start(), end_pos))
            real_params, names, mname = tmpl
            for k, inst in enumerate(names):
                found.append({"name": inst, "start": m.start(), "body": m.end(),
                              "end": end_pos, "definition": is_definition,
                              "arity": _arity(real_params), "rtype": " ".join(m.group(1).split()),
                              "static": bool(re.search(r"\bstatic\b", m.group(1))),
                              "params": real_params, "generated_by": mname,
                              "choice": {mname: k}, "template": k})
            continue
        if is_definition:
            covered.append((m.start(), end_pos))
        found.append({"name": fname, "start": m.start(), "body": m.end(),
                      "end": end_pos, "definition": is_definition,
                      "arity": _arity(m.group(3)),
                      "rtype": " ".join(m.group(1).split()),
                      "static": bool(re.search(r"\bstatic\b", m.group(1))),
                      # `__weak` default: an architecture may override it at link time
                      "weak": bool(re.search(r"\b__weak\b|\bweak\b\s*\)\)",
                                             masked[m.start():m.start(2)])),
                      "params": m.group(3)})
    # `BPF_CALL_2(bpf_map_lookup_elem, ...) { }` at line start, no return type:
    # a macro that GENERATES a function named by its first argument
    for m in _GEN_DEF_RE.finditer(masked):
        if m.group(1).startswith(("SYSCALL_DEFINE", "COMPAT_SYSCALL_DEFINE")):
            continue
        if any(lo < m.start() < hi for lo, hi in covered):
            continue
        close = _paren_end(masked, masked.index("(", m.start()))
        brace = masked.find("{", close) if close > 0 else -1
        if brace < 0 or masked[close + 1:brace].strip():
            continue
        end_pos = _brace_end(masked, brace)
        covered.append((m.start(), end_pos))
        found.append({"name": m.group(2), "start": m.start(), "body": brace + 1,
                      "end": end_pos, "definition": True, "arity": -1,
                      "rtype": m.group(1), "static": False, "params": "",
                      "generated_by": m.group(1)})
    # SYSCALL_DEFINEn(name, ...) { ... }: the kernel's user-facing entry points
    for m in _SYSCALL_RE.finditer(masked):
        if any(lo < m.start() < hi for lo, hi in covered):
            continue
        close = _paren_end(masked, masked.index("(", m.start()))
        brace = masked.find("{", close)
        if close < 0 or brace < 0 or masked[close + 1:brace].strip():
            continue
        end_pos = _brace_end(masked, brace)
        covered.append((m.start(), end_pos))
        found.append({"name": f"sys_{m.group(2)}", "start": m.start(), "body": brace + 1,
                      "end": end_pos, "definition": True, "arity": int(m.group(1)),
                      "rtype": "long", "static": False, "params": "",
                      "entrypoint": f"syscall {m.group(2)}"})
    if lang == "cpp":
        # C++: out-of-class definitions `int Engine::step(int n) const { }`
        for m in _CPP_METHOD_RE.finditer(decl_view):
            if any(lo < m.start() < hi for lo, hi in covered):
                continue
            brace = m.end() - 1
            end_pos = _brace_end(masked, brace)
            covered.append((m.start(), end_pos))
            owner = m.group(1).rstrip(":").split("::")[-1]
            found.append({"name": m.group(2), "qual": f"{owner}.{m.group(2)}",
                          "start": m.start(), "body": brace + 1, "end": end_pos,
                          "definition": True, "arity": _arity(m.group(3)), "rtype": "",
                          "static": False, "params": m.group(3)})
    found.sort(key=lambda f: f["start"])
    plain_taken: set[str] = set()
    for f in sorted(found, key=lambda f: (not f["definition"], f["start"])):
        k = node_key(rel, f.get("qual") or f["name"])
        if k in seen or k in plain_taken:
            k = node_key(rel, f"{f.get('qual') or f['name']}@{_line_for(starts, f['start'])}")
        plain_taken.add(k)
        f["key"] = k
    function_spans: list[tuple[int, int, str]] = []
    fn_locals: dict[str, set[str]] = {}
    fn_params: dict[str, list] = {}
    dead_lines: dict[str, set[int]] = {}
    inst_dead: dict[tuple, set[int]] = {}
    called_locals: dict[str, set[str]] = {}
    name_of: dict[str, str] = {f["key"]: f["name"] for f in found}
    local_funcs: set[str] = set()
    func_nodes: dict[str, NodeRec] = {}
    for f in found:
        key, name = f["key"], f["name"]
        seen.add(key)
        line = _line_for(starts, f["start"])
        end_line = _line_for(starts, f["end"])
        local_funcs.add(name)
        meta = {
            "language": lang,
            "arity": f["arity"],
            "definition": f["definition"],
            "declaration": not f["definition"],
            "return_type": f["rtype"],
        }
        if f["static"]:
            meta["static"] = True
        if f.get("weak"):
            meta["weak"] = True
        if f.get("entrypoint"):
            meta["entrypoint"] = f["entrypoint"]
        if f.get("generated_by"):
            meta["generated_by"] = f["generated_by"]
        if f.get("choice"):
            meta["template_instance"] = f["template"]
        if f["definition"] and f["static"] and config_off.get(line):
            # `#ifdef CONFIG_X int f(); #else static inline int f() {} #endif`:
            # a stub compiled only with the option OFF; the linker prefers
            # the real definition when both are visible
            meta["config_stub"] = config_off[line]
        node = NodeRec(key, name, "function", rel, line, end_line,
                       lines[line - 1].strip()[:180], None, meta)
        func_nodes.setdefault(name, node)
        if f["definition"]:
            func_nodes[name] = node
        ex.nodes.append(node)
        ex.edges.append(EdgeRec(file_key, key, "contains", "EXTRACTED",
                                1.0, 1.0, rel, line))
        # the kernel-doc / comment block right above belongs to the function
        ex.chunks.extend(make_chunks(key, rel, lines, _doc_start(lines, line), end_line))
        if f["definition"]:
            function_spans.append((f["start"], f["end"], key))
            body = masked[f["body"]:f["end"]]
            seen_calls: set[str] = set()
            # names that hold function pointers here: parameters (any callable
            # parameter, e.g. `void (*complete)(struct request *)`) and local
            # `int (*fp)(int)` variables — calling them is an indirect call
            plist = _param_list(f.get("params", ""))
            local_ptrs = ({x for x in plist if x} | set(_LOCAL_FP_RE.findall(body))
                          | {lm.group(2) for lm in _LOCAL_DECL_RE.finditer(body)
                             if lm.group(1) not in _NOT_A_TYPE and lm.group(1) not in _SKIP_CALLS})
            fn_locals[key] = local_ptrs
            fn_params[key] = plist
            dead_here: set[int] = set()
            if f.get("choice"):
                (mname, kk), = f["choice"].items()
                if (mname, kk) not in inst_dead:
                    inst_dead[(mname, kk)] = _instance_dead_lines(
                        masked, macros, mname, kk, 0, len(masked) - 1, starts)
                dead_here = inst_dead[(mname, kk)]
                if dead_here:
                    dead_lines[key] = dead_here
            for cm in _CALL_RE.finditer(body):
                callee = cm.group(1)
                if dead_here and _line_for(starts, f["body"] + cm.start()) in dead_here:
                    continue                  # another template instance's code
                before = body[max(0, cm.start() - 3):cm.start()].rstrip()
                if before.endswith(("->", ".")):
                    continue                  # `ops->complete(`: a member call (dispatch)
                if callee in local_ptrs:
                    called_locals.setdefault(key, set()).add(callee)
                    continue
                if callee in macros:
                    # a file-local macro that names a function: `FNAME(walk_addr)(...)`
                    # or `#define gpte_to_gfn_lvl FNAME(gpte_to_gfn_lvl)` — call
                    # the function it expands to (in this template instance)
                    alias, fnlike = _alias_call(callee, body, cm.end(), macros,
                                                f["body"] + cm.start(), f.get("choice"))
                    if alias:
                        if alias != name and alias not in seen_calls:
                            seen_calls.add(alias)
                            ex.raw_calls.append(RawCall(
                                key, alias, file=rel,
                                line=_line_for(starts, f["body"] + cm.start())))
                        if fnlike:
                            continue          # `FNAME(x)(...)`: the macro itself is not called
                        # `CC(...)` with `#define CC KVM_..._CHECK`: CC is used too
                    if dead_here and callee not in seen_calls:
                        # a macro defined once per template branch: this
                        # instance uses the definition of its own branch
                        defs = macros.active(callee, f["body"] + cm.start())
                        live = [d for d in defs if _line_for(starts, d.pos) not in dead_here]
                        if len(defs) > 1 and len(live) == 1:
                            tkey = macro_key_at.get(_line_for(starts, live[0].pos))
                            if tkey:
                                seen_calls.add(callee)
                                ex.raw_calls.append(RawCall(
                                    key, callee, file=rel, target=tkey,
                                    line=_line_for(starts, f["body"] + cm.start())))
                                continue
                if callee not in _SKIP_CALLS and callee != name and callee not in seen_calls:
                    seen_calls.add(callee)
                    ex.raw_calls.append(RawCall(key, callee, file=rel,
                                                line=_line_for(starts, f["body"] + cm.start())))
    function_spans.sort()

    span_starts = [lo for lo, _hi, _k in function_spans]

    def enclosing(pos: int) -> str | None:
        i = bisect.bisect_right(span_starts, pos) - 1
        if i >= 0 and function_spans[i][0] <= pos <= function_spans[i][1]:
            return function_spans[i][2]
        return None

    # -- typedefs of structs: `typedef struct other other_t;`,
    # `typedef struct [tag] { ... } name_t;` (an anonymous one is named name_t)
    for tm in _TYPEDEF_RE.finditer(masked):
        ex.raw_refs.append(RawRef("typedef", file_key, tm.group(2), stype=tm.group(1),
                                  file=rel, line=_line_for(starts, tm.start())))
    for tm in _TYPEDEF_BODY_RE.finditer(masked):
        close = _brace_end(masked, tm.end() - 1)
        nm = re.match(rf"\s*({_IDENT})\s*[;,\[]", masked[close + 1:close + 120])
        if not nm:
            continue
        tag = tm.group(1) or nm.group(1)
        if tag != nm.group(1):
            ex.raw_refs.append(RawRef("typedef", file_key, nm.group(1), stype=tag,
                                      file=rel, line=_line_for(starts, tm.start())))
        if tm.group(1) is None and tag not in layouts:
            kind = re.match(r"typedef\s+(struct|union)", masked[tm.start():]).group(1)
            lay = c_pp.Layout(kind=kind, span=(tm.start(), tm.end() - 1, close))
            c_pp._members(masked[tm.end():close], tag, lay)
            layouts[tag] = lay
            # `typedef struct { ... } name_t;`: no tag, so _STRUCT_RE never
            # made a node; the typedef name is the only name it has
            tkey = node_key(rel, tag)
            if tkey not in seen:
                seen.add(tkey)
                line, end_line = _line_for(starts, tm.start()), _line_for(starts, close)
                ex.nodes.append(NodeRec(tkey, tag, kind, rel, line, end_line,
                                        lines[line - 1].strip()[:180], None,
                                        {"c_kind": kind, "typedef": True}))
                ex.edges.append(EdgeRec(file_key, tkey, "contains", "EXTRACTED",
                                        1.0, 1.0, rel, line))
                ex.chunks.extend(make_chunks(tkey, rel, lines, _doc_start(lines, line),
                                             end_line))
                _member_nodes(ex, rel, tkey, tag, lay, masked, starts, lines, seen)
            for fld in lay.flat.values():
                if fld.ftype and fld.ftype not in _PRIMITIVES:
                    ex.raw_refs.append(RawRef("member", file_key, fld.ftype, field=fld.name,
                                              stype=tag, file=rel,
                                              line=_line_for(starts, tm.start())))

    # -- struct pointer members: `struct tcf_proto { const struct tcf_proto_ops *ops; }`
    struct_spans: list[tuple[int, int]] = []
    member_seen: set[tuple[str, str]] = set()
    for m in _STRUCT_BODY_RE.finditer(masked):
        open_pos = m.end() - 1
        close_pos = _brace_end(masked, open_pos)
        struct_spans.append((open_pos, close_pos))
        body = masked[open_pos + 1:close_pos]
        for dm in _MEMBER_DECL_RE.finditer(body):
            typ, member = dm.group(1), dm.group(2)
            if typ in _DECL_NOISE or typ in _PRIMITIVES:
                continue
            member_seen.add((m.group(1), member))
            ex.raw_refs.append(RawRef("member", file_key, typ, field=member,
                                      stype=m.group(1), file=rel,
                                      line=_line_for(starts, open_pos + 1 + dm.start())))
        # embedded aggregates (`struct kvm_vcpu_arch arch;`) and named
        # anonymous unions (`union { ... } u;`, typed as the struct itself:
        # `opcode.u.execute` is slot opcode.execute) type member chains too
        lay = layouts.get(m.group(1))
        for fld in (lay.flat.values() if lay else ()):
            if (fld.ftype and fld.ftype not in _PRIMITIVES
                    and (m.group(1), fld.name) not in member_seen):
                member_seen.add((m.group(1), fld.name))
                ex.raw_refs.append(RawRef("member", file_key, fld.ftype, field=fld.name,
                                          stype=m.group(1), file=rel,
                                          line=_line_for(starts, open_pos)))

    # -- initializers: designated slots `.change = route4_change`, file-scope
    # positional tables `{ charge, &other }`, `[IDX] = fn` handler arrays.
    # File-local macros are expanded first (`I(flags, em_mov)` ->
    # `{ .flags = flags, .u.execute = (em_mov) }`), and nested braces get
    # their struct type from the file's struct layouts.
    table_entries: set[str] = set()
    var_names: set[str] = set()
    table_vars: set[str] = set()          # file-scope arrays of function pointers
    # member names that hold function pointers in this file (designated
    # initializers, member calls, `(*f)` members): arguments naming them are
    # followed into parameters (`register(h->doit)` -> `link->doit = doit`)
    fp_fields: set[str] = set(_MEMBER_CALL_RE.findall(masked))
    for lay in layouts.values():
        fp_fields.update(f.name for f in lay.flat.values() if f.pointer and f.ftype is None)
    init_spans: list[tuple[int, int]] = []
    for eq, brace, end in _initializers(masked, macros):
        if any(lo < eq < hi for lo, hi in init_spans):
            continue                          # nested `= {` inside an outer initializer
        init_spans.append((brace, end))
        cut = max(masked.rfind(";", 0, eq), masked.rfind("}", 0, eq),
                  masked.rfind("{", 0, eq), eq - 400)
        decl = masked[cut + 1:eq]
        stype, var, is_array = _declarator(decl)
        rank = len(re.findall(r"\[[^\]]*\]", decl)) if is_array else 0
        holder_fn = enclosing(eq)
        regs = _initializer_regs(masked, brace, end, stype, rank, macros, layouts)
        regs = [r for r in regs if r[1] not in _VALUE_NOISE and r[1] not in _SKIP_CALLS
                and (r[0] is not None or holder_fn is None or r[2] or r[1] in local_funcs)]
        fp_fields.update(r[0] for r in regs if r[0])
        holder = holder_fn or file_key
        if holder_fn is None and var:          # every file-scope table is a symbol
            vkey = node_key(rel, var)
            line, end_line = _line_for(starts, eq), _line_for(starts, end)
            if vkey not in seen:
                seen.add(vkey)
                ex.nodes.append(NodeRec(vkey, var, "variable", rel, line, end_line,
                                        lines[line - 1].strip()[:180], None,
                                        {"struct": stype} if stype else None))
                ex.edges.append(EdgeRec(file_key, vkey, "contains", "EXTRACTED",
                                        1.0, 1.0, rel, line))
                ex.chunks.extend(make_chunks(vkey, rel, lines, line, end_line))
            if regs:
                var_names.add(var)
            holder = vkey
        for field_name, ident, _amp, st, pos, alt, in_table in regs:
            table = None
            if field_name is None:
                table_entries.add(ident)
                if in_table and holder_fn is None and var:
                    table = var
                    table_vars.add(var)
            ex.raw_refs.append(RawRef("register", holder, ident, field=field_name,
                                      stype=st, file=rel, line=_line_for(starts, pos),
                                      table=table, alt=alt))

    # -- inside function bodies: member assignments, member-call dispatch,
    # callbacks handed to other calls, subscript dispatch over local tables
    fp_arg_re = (re.compile(r"(?:->|\.)\s*(?:" + "|".join(sorted(map(re.escape, fp_fields)))
                            + r")\s*[,)]") if fp_fields else None)
    interesting = local_funcs | var_names
    occ_re = (re.compile(r"\b(" + "|".join(sorted(map(re.escape, interesting),
                                                    key=len, reverse=True))
                         + r")\b(?!\s*\()") if interesting else None)
    for lo, hi, key in function_spans:
        body_start = masked.find("{", lo, hi + 1)
        if body_start < 0:
            continue
        body = masked[body_start:hi]
        var_struct = _VarTypes(masked[lo:hi + 1])
        locals_ = fn_locals.get(key, set())
        for am in _ASSIGN_RE.finditer(body):
            field_name, amp, rhs = am.group(1), am.group(2) == "&", am.group(3)
            lhs = _typed_chain(_chain_before(body, am.start()), var_struct, locals_)
            rparts = _chain_parts(rhs)
            line = _line_for(starts, body_start + am.start())
            if len(rparts) == 1:
                ident = rparts[0]
                params = fn_params.get(key, [])
                if ident in params and ident not in local_funcs and not amp:
                    # `link->doit = doit;` with doit a parameter: the slot takes
                    # whatever the callers pass in that position — unless the
                    # parameter was reassigned first (`cb = dflt; b->y = cb;`):
                    # then the new value is stored (and the caller's only if
                    # the reassignment is conditional: `if (!cb) cb = dflt;`)
                    keep_fill = True
                    for rm in re.finditer(rf"(?<![\w.>]){re.escape(ident)}\s*=(?!=)\s*"
                                          rf"(?:\([^()]*\)\s*)?&?\s*({_IDENT})\s*;",
                                          body[:am.start()]):
                        pre = body[max(0, rm.start() - 200):rm.start()].rstrip()
                        if not (pre.endswith(")") or pre.endswith("else")):
                            keep_fill = False
                        if rm.group(1) not in _VALUE_NOISE:
                            ex.raw_refs.append(RawRef("register", key, rm.group(1),
                                                      field=field_name, file=rel,
                                                      line=line, **lhs))
                    if keep_fill:
                        ex.raw_refs.append(RawRef("paramfill", key, name_of[key],
                                                  field=field_name,
                                                  arity=params.index(ident),
                                                  file=rel, line=line, **lhs))
                    continue
                # a function of this file, or of an included header (template
                # instances `paging64_page_fault`): any identifier that is not a
                # local / parameter / CONSTANT; the linker keeps only functions
                if (amp or ident in local_funcs or (ident not in locals_
                                                    and not ident.isupper()
                                                    and ident not in var_struct)) \
                        and ident not in _VALUE_NOISE:
                    # `vcpu->arch.complete_userspace_io = complete_emulated_mmio;`
                    ex.raw_refs.append(RawRef("register", key, ident, field=field_name,
                                              file=rel, line=line, **lhs))
            elif not amp:
                # `ctxt->execute = opcode.u.execute;`: slot-to-slot copy
                src = _typed_chain(".".join(rparts[:-1]), var_struct, locals_) \
                    if rparts[0] not in local_funcs else None
                if src is not None:
                    ex.raw_refs.append(RawRef("slotcopy", key, rparts[-1], field=field_name,
                                              file=rel, line=line, extra=src, **lhs))
        for cm in _MEMBER_CALL_RE.finditer(body):
            before = body[max(0, cm.start() - 160):cm.start()]
            pm = _PREV_HOP_RE.search(before)
            # `q->ops->change(` with `struct Qdisc *q` declared here: the
            # linker walks Qdisc.ops -> Qdisc_ops and calls exactly that slot;
            # `kvm_x86_ops.foo(` on a global: typed by its declaration
            base_type, hops, gbase = None, None, None
            ch = _CHAIN_RE.search(before)
            if ch and (ch.start() == 0 or before[ch.start() - 1] not in ")]>."):
                parts = [x.strip() for x in re.split(r"->|\.", ch.group(1))]
                if parts[0] in var_struct:
                    base_type, hops = var_struct[parts[0]], ".".join(parts[1:])
                elif parts[0] not in locals_:
                    gbase, hops = parts[0], ".".join(parts[1:])
            ex.raw_refs.append(RawRef("dispatch", key, cm.group(1), field=cm.group(1),
                                      prev=pm.group(1) if pm else None, file=rel,
                                      stype=base_type, recv=hops, base=gbase,
                                      line=_line_for(starts, body_start + cm.start())))
        # calls through a local function-pointer variable: `cui = vcpu->arch.cb;
        # cui(vcpu)` dispatches through slot cb; `fn = a ? f : g` is not followed
        fp_src: dict[str, list[tuple[bool, str]]] = defaultdict(list)
        cl = called_locals.get(key)
        if cl and "=" in body:
            for rx in (_FP_INIT_RE, _VAR_ASSIGN_RE):
                for vm in rx.finditer(body):
                    if vm.group(1) in cl:
                        fp_src[vm.group(1)].append((vm.group(2) == "&", vm.group(3)))
        if fp_src:
            called = {cm.group(1): cm for cm in _CALL_RE.finditer(body)
                      if cm.group(1) in fp_src
                      and not body[max(0, cm.start() - 3):cm.start()].rstrip().endswith(("->", "."))}
            for var, cm in called.items():
                line = _line_for(starts, body_start + cm.start())
                srcs = {s for s in fp_src[var]}
                for amp, rhs in sorted(srcs):
                    rparts = _chain_parts(rhs)
                    if len(rparts) == 1:
                        if rparts[0] not in _VALUE_NOISE and rparts[0] not in locals_:
                            ex.raw_calls.append(RawCall(key, rparts[0], file=rel, line=line,
                                                        ambiguous=len(srcs) > 1))
                    elif not amp:
                        src = _typed_chain(".".join(rparts[:-1]), var_struct, locals_)
                        ex.raw_refs.append(RawRef("dispatch", key, rparts[-1], field=rparts[-1],
                                                  prev=rparts[-2], file=rel, line=line, **src))
        # `static_call(key)(...)`, `kvm_x86_call(handle_exit)(...)`
        for mm in (_MACRO_CALLEE_RE.finditer(body)
                   if (")(" in body or ") (" in body) else ()):
            if mm.group(1) in _SKIP_CALLS or mm.group(1) in locals_:
                continue
            ex.raw_refs.append(RawRef("dispatch", key, mm.group(2), field=mm.group(2),
                                      wrap=mm.group(1), file=rel,
                                      line=_line_for(starts, body_start + mm.start())))
        if occ_re is not None:
            for om in occ_re.finditer(body):
                ident = om.group(1)
                b = om.start() - 1
                while b >= 0 and body[b] in " \t\n":
                    b -= 1
                if b >= 0 and body[b] == "&":
                    b -= 1
                    while b >= 0 and body[b] in " \t\n":
                        b -= 1
                a = om.end()
                while a < len(body) and body[a] in " \t\n":
                    a += 1
                if b < 0 or body[b] not in "(," or a >= len(body) or body[a] not in ",)":
                    continue
                if body[b] == "(" and body[a] == ")" and \
                        body[a + 1:a + 40].lstrip().startswith("("):
                    continue                  # `kvm_x86_call(vcpu_run)(...)`: a key, not a value
                recv, idx = _receiver_arg(body, b)
                if recv and recv not in _SKIP_CALLS and recv not in _NON_USE_CALLS:
                    ex.raw_refs.append(RawRef("fnarg", key, ident, recv=recv, file=rel,
                                              arity=idx,
                                              line=_line_for(starts, body_start + om.start())))
        # member-chain arguments naming a function-pointer member:
        # `rtnl_register_internal(..., handler->doit, ...)`
        for cm in (_CALL_ARGS_RE.finditer(body) if fp_arg_re is not None
                   and fp_arg_re.search(body) else ()):
            callee = cm.group(1)
            if callee in _SKIP_CALLS or callee in _NON_USE_CALLS or callee in locals_:
                continue
            if body[max(0, cm.start() - 3):cm.start()].rstrip().endswith(("->", ".")):
                continue                      # a member call, not the function `callee`
            args = cm.group(2)
            if "->" not in args and "." not in args:
                continue
            for i, (aa, bb) in enumerate(c_pp.split_top(args)):
                arg = args[aa:bb].strip()
                if not re.fullmatch(_CHAIN, arg) or not re.search(r"->|\.", arg):
                    continue
                parts = _chain_parts(arg)
                if parts[-1] not in fp_fields:
                    continue
                src = _typed_chain(".".join(parts[:-1]), var_struct, locals_)
                ex.raw_refs.append(RawRef("chainarg", key, callee, field=parts[-1],
                                          arity=i, extra=src, file=rel,
                                          line=_line_for(starts, body_start + cm.start())))
        # `handlers[i](...)`: through that array's entries (a table slot); a
        # subscript call on anything else keeps the coarse "any table entry"
        subs = [sm for sm in _SUBSCRIPT_NAME_RE.finditer(body) if sm.group(1) not in locals_]
        for sm in subs:
            ex.raw_refs.append(RawRef("dispatch", key, sm.group(1), table=sm.group(1),
                                      file=rel,
                                      line=_line_for(starts, body_start + sm.start())))
        if table_entries and _SUBSCRIPT_CALL_RE.search(body) \
                and not (subs and all(sm.group(1) in table_vars for sm in subs)):
            for candidate in sorted(table_entries):
                ex.raw_calls.append(RawCall(key, candidate, file=rel,
                                            line=_line_for(starts, lo), via_table=True))

    # -- static calls (keys, wrappers) and global struct variables: the
    # linker types `kvm_x86_ops.handle_exit` and `static_call(kvm_x86_X)` by them
    ex.raw_refs.extend(_static_calls(rel, file_key, masked, starts, macros, enclosing))
    gvar_seen: set[tuple[str, str]] = set()
    for gm in _GVAR_RE.finditer(masked):
        pos = gm.start(2)
        if enclosing(pos) is not None or any(lo < pos < hi for lo, hi in struct_spans) \
                or _inside_parens(masked, pos) or macros.enclosing(pos) is not None:
            continue
        k = (gm.group(1), gm.group(2))
        if k in gvar_seen or gm.group(2) in _DECL_NOISE:
            continue
        gvar_seen.add(k)
        ex.raw_refs.append(RawRef("gvar", file_key, gm.group(2), stype=gm.group(1),
                                  file=rel, line=_line_for(starts, pos)))

    # -- file scope: `module_init(foo_init);` `EXPORT_SYMBOL(f);`
    # `DEVICE_ATTR(x, 0644, show, store);` make functions reachable
    for cm in _CALL_ARGS_RE.finditer(masked):
        pos = cm.start()
        macro = cm.group(1)
        if enclosing(pos) is not None or any(lo < pos < hi for lo, hi in init_spans):
            continue
        if macro in local_funcs or macro in _SKIP_CALLS:
            continue                          # a declaration, not an invocation
        for arg in cm.group(2).split(","):
            am = re.fullmatch(rf"\s*&?\s*({_IDENT})\s*", arg)
            if not am or am.group(1) not in local_funcs:
                continue
            fn = am.group(1)
            ex.raw_refs.append(RawRef("register", file_key, fn, file=rel,
                                      line=_line_for(starts, pos)))
            if _ENTRY_MACROS.match(macro) and fn in func_nodes:
                node = func_nodes[fn]
                node.meta = dict(node.meta or {}, entrypoint=macro)

    # -- template instances: code under `#if PTTYPE == 32` exists only in the
    # instance whose naming macro was defined under PTTYPE == 32
    if dead_lines:
        ex.raw_calls = [c for c in ex.raw_calls
                        if c.line not in dead_lines.get(c.caller_key, ())]
        ex.raw_refs = [r for r in ex.raw_refs
                       if r.line not in dead_lines.get(r.src_key, ())]
    return ex


_PP_COND_RE = re.compile(r"^\s*(\w+)\s*(==|!=)\s*(\w+)\s*$")


def _instance_dead_lines(masked: str, macros: c_pp.MacroTable, mname: str, k: int,
                         lo: int, hi: int, starts: list[int]) -> set[int]:
    """Lines of [lo, hi] compiled out for template instance k: the k-th
    definition of `mname` sits under `#if/#elif VAR == VAL`; body conditions
    `VAR ==/!= X` are decided by that binding (anything else stays live)."""
    defs = macros.active(mname, lo)
    if k >= len(defs):
        return set()
    lines = masked.split("\n")
    def_line = _line_for(starts, defs[k].pos)
    stack: list[str] = []
    for i in range(def_line - 1):
        m = _PP_RE.match(lines[i])
        if not m:
            continue
        kw = m.group(1)
        if kw in ("if", "ifdef", "ifndef"):
            stack.append(m.group(2).strip() if kw == "if" else "")
        elif kw == "elif" and stack:
            stack[-1] = m.group(2).strip()
        elif kw == "else" and stack:
            stack[-1] = ""
        elif kw == "endif" and stack:
            stack.pop()
    cond = None
    for c in reversed(stack):
        bm = _PP_COND_RE.match(c)
        if bm and bm.group(2) == "==":
            cond = (bm.group(1), bm.group(3))
            break
    if cond is None:
        return set()
    var, val = cond

    def ev(text: str):
        cm = _PP_COND_RE.match(text)
        if not cm or cm.group(1) != var:
            return None
        same = cm.group(3) == val
        return same if cm.group(2) == "==" else not same
    dead: set[int] = set()
    frames: list[list] = []                       # [state, some_branch_taken]
    first, last = _line_for(starts, lo), _line_for(starts, hi)
    for ln in range(first, min(last, len(lines)) + 1):
        m = _PP_RE.match(lines[ln - 1])
        if m:
            kw, text = m.group(1), m.group(2).strip()
            if kw == "if":
                st = ev(text)
                frames.append([st, st is True])
            elif kw in ("ifdef", "ifndef"):
                frames.append([None, False])
            elif kw == "elif" and frames:
                taken = frames[-1][1]
                st = False if taken else ev(text)
                frames[-1] = [st, taken or st is True]
            elif kw == "else" and frames:
                prev, taken = frames[-1]
                frames[-1] = [False if taken else (True if prev is False else None), True]
            elif kw == "endif" and frames:
                frames.pop()
            continue
        if any(fr[0] is False for fr in frames):
            dead.add(ln)
    return dead


_MACRO_INIT_RE = re.compile(rf"=\s*({_IDENT})\s*\(")
# `static int FNAME(walk)(` : a definition named by a one-argument macro
_TEMPLATE_DEF_RE = re.compile(
    rf"^[ \t]*(?:(?:static|inline|const|unsigned|struct)\s+)*{_IDENT}[\s*]+({_IDENT})"
    rf"\s*\(\s*{_IDENT}\s*\)\s*\(", re.MULTILINE)
_DIRECTIVE_LINE_RE = re.compile(r"^[ \t]*#.*$", re.MULTILINE)
_ANY_IDENT_RE = re.compile(_IDENT)


def _template_names(fname: str, params: str, macros: c_pp.MacroTable,
                    pos: int) -> tuple[str, list[str], str] | None:
    """`FNAME(page_fault)(struct kvm_vcpu *vcpu)`: FNAME is a file-local
    one-parameter macro -> (real parameter text, [name per definition])."""
    defs = macros.active(fname, pos)
    if not defs:
        return None
    if defs[0].params is None:
        # `#define gpte_to_gfn_lvl FNAME(gpte_to_gfn_lvl)` then
        # `static gfn_t gpte_to_gfn_lvl(...)`: named through an alias whose
        # expansion depends on a multiply-defined naming macro
        try:
            ex = c_pp.Expander(macros, pos)
            ex.expand(fname)
        except (c_pp._Budget, RecursionError):
            return None
        if len(ex.seen_multi) != 1:
            return None
        mname = next(iter(ex.seen_multi))
        text, real = fname, params
    else:
        pm = re.match(rf"\s*({_IDENT})\s*\)\s*\((.*)$", params, re.S)
        if len(defs[0].params) != 1 or not pm:
            return None
        mname, text, real = fname, f"{fname}({pm.group(1)})", pm.group(2)
    names: list[str] = []
    for k in range(min(len(macros.active(mname, pos)), 8)):
        try:
            out = c_pp.Expander(macros, pos, {mname: k}).expand(text).strip()
        except (c_pp._Budget, RecursionError):
            continue
        if re.fullmatch(_IDENT, out) and out != fname and out not in names:
            names.append(out)
    return (real, names, mname) if len(names) > 1 or (names and defs[0].params) else None


def _alias_call(callee: str, body: str, after: int, macros: c_pp.MacroTable,
                pos: int, choice: dict | None) -> tuple[str | None, bool]:
    """(function a file-local macro call names, function-like?): `M(x)(...)`
    or object-like `M(...)` whose expansion is a single identifier."""
    defs = macros.active(callee, pos)
    if not defs:
        return None, False
    fnlike = defs[0].params is not None
    if fnlike:
        am = re.match(rf"\s*({_IDENT})\s*\)\s*\(", body[after:after + 200])
        if not am or len(defs[0].params) != 1:
            return None, True
        text = f"{callee}({am.group(1)})"
    else:
        text = callee
    try:
        out = c_pp.Expander(macros, pos, choice).expand(text).strip()
    except (c_pp._Budget, RecursionError):
        return None, fnlike
    return (out if re.fullmatch(_IDENT, out) and out != callee else None), fnlike


def _initializers(masked: str, macros: c_pp.MacroTable):
    """(eq, start, end) of every initializer: `= { ... }`, and `= M(...)`
    where M is a file-local macro expanding to a brace initializer
    (`static const struct opcode ud = I(SrcNone, emulate_ud);`)."""
    found = []
    for im in _INIT_RE.finditer(masked):
        eq, brace = im.start(), im.end() - 1
        if eq > 0 and masked[eq - 1] in "=!<>":
            continue
        found.append((eq, brace, _brace_end(masked, brace)))
    for mm in _MACRO_INIT_RE.finditer(masked):
        eq = mm.start()
        if eq > 0 and masked[eq - 1] in "=!<>":
            continue
        defs = macros.active(mm.group(1), eq)
        if not defs or defs[0].params is None or not defs[0].body.startswith("{"):
            continue
        close = _paren_end(masked, mm.end() - 1)
        if close > 0:
            found.append((eq, mm.start(1), close))
    found.sort()
    return found


def _initializer_regs(masked: str, start: int, end: int, stype: str | None, rank: int,
                      macros: c_pp.MacroTable, layouts: dict) -> list[tuple]:
    """Function-like values of one initializer:
    [(field, ident, address_taken, owner struct, source pos, config_alt, table_entry)].
    The primary expansion first; then each config alternative of a macro used
    in it (`#ifdef X #define op(n) vt_##n #else #define op(n) vmx_##n`) adds
    the values only it produces, flagged."""
    span = _DIRECTIVE_LINE_RE.sub(lambda m: " " * len(m.group(0)),
                                  masked[start:end + 1])
    texts: list[tuple[str, list | None, bool]] = []
    if any(n in macros for n in set(_ANY_IDENT_RE.findall(span))):
        r = c_pp.expand_mapped(macros, span, start)
        if r is not None:
            texts.append((r[0], r[1], False))
            for name in sorted(r[2].seen_multi):
                for k in range(1, min(len(macros.active(name, start)), 4)):
                    r2 = c_pp.expand_mapped(macros, span, start, {name: k})
                    if r2 is not None:
                        texts.append((r2[0], r2[1], True))
    if not texts:
        texts.append((span, None, False))
    out: list[tuple] = []
    have: set[tuple] = set()
    for text, segs, alt in texts:
        def src(p: int) -> int:
            return c_pp.source_pos(segs, p) if segs else start + p
        ob = text.find("{")
        if ob < 0:
            continue
        hits: list[c_pp.InitHit] = []
        try:
            c_pp.walk_initializer(text, ob, stype, rank, layouts, hits)
        except RecursionError:
            hits = []
        pairs = {(h.field, h.ident) for h in hits}
        idents = {h.ident for h in hits}
        for h in hits:
            k = (h.field, h.ident, h.stype)
            if k not in have:
                have.add(k)
                out.append((h.field, h.ident, h.amp, h.stype, src(h.pos), alt,
                            h.in_array and h.depth == 1))
        # regex fallback over the same text: values the walker cannot see
        # (inside an unexpanded header macro's arguments)
        for dm in _DESIG_RE.finditer(text):
            if (dm.group(1), dm.group(3)) in pairs:
                continue
            depth = text.count("{", ob, dm.start()) - text.count("}", ob, dm.start())
            top = depth == 1 or (rank > 0 and depth == 2)
            k = (dm.group(1), dm.group(3), stype if top else None)
            if k not in have:
                have.add(k)
                out.append((dm.group(1), dm.group(3), dm.group(2) == "&", k[2],
                            src(dm.start()), alt, False))
        for pm in _POSITIONAL_RE.finditer(text):
            if pm.group(2) in idents:
                continue
            k = (None, pm.group(2), None)
            if k not in have:
                have.add(k)
                out.append((None, pm.group(2), pm.group(1) == "&", None,
                            src(pm.start()), alt, False))
    return out


def _chain_parts(chain: str) -> list[str]:
    return [re.sub(r"\[[^\]]*\]", "", x).strip() for x in re.split(r"->|\.", chain)]


def _chain_before(body: str, pos: int) -> str | None:
    """The receiver chain ending right before `body[pos]` (`vcpu->arch` in
    `vcpu->arch.cb = ...`), or None when it starts after a call / cast /
    subscript of an expression (`foo(x)->cb`, `((T *)p)->cb`)."""
    window = body[max(0, pos - 200):pos]
    m = _CHAIN_END_RE.search(window)
    if not m:
        return None
    k = m.start() - 1
    # `(T *)p->cb` / `x[i]p` are adjacent to the chain; `if (c) p->cb = fn;`
    # has a statement boundary (whitespace) after the `)` and is a plain chain
    if k >= 0 and window[k] in ")]":
        return None
    while k >= 0 and window[k] in " \t\n":
        k -= 1
    if k >= 0 and (window[k] == "." or (k >= 1 and window[k - 1:k + 1] == "->")):
        return None                            # the chain continues further left
    if m.start() == 0 and pos > 200:
        return None
    return m.group(1)


def _typed_chain(chain: str | None, var_struct: dict[str, str],
                 locals_: set[str] = frozenset()) -> dict:
    """{stype, recv, base} for a receiver chain: the root's declared type
    when it is a parameter/local, else (only when it is NOT a parameter or
    local of unknown type) its name for a global lookup."""
    if not chain:
        return {"stype": None, "recv": None, "base": None}
    parts = _chain_parts(chain)
    hops = ".".join(parts[1:])
    if parts[0] in var_struct:
        return {"stype": var_struct[parts[0]], "recv": hops, "base": None}
    if parts[0] in locals_:
        return {"stype": None, "recv": None, "base": None}
    return {"stype": None, "recv": hops, "base": parts[0]}


def _key_template(expr: str, params: list[str]) -> str | None:
    """`kvm_x86_##func` with params [func] -> "kvm_x86_{}"; `foo_key` -> "foo_key"."""
    parts = [p.strip() for p in expr.split("##")]
    if not all(re.fullmatch(_IDENT, p) for p in parts):
        return None
    tpl = "".join("{}" if p in params else p for p in parts)
    return tpl if tpl.count("{}") <= 1 else None


def _static_calls(rel: str, file_key: str, masked: str, starts: list[int],
                  macros: c_pp.MacroTable, enclosing) -> list[RawRef]:
    """`static_call_update(KEY, VALUE)` / DEFINE_/DECLARE_STATIC_CALL*(KEY, VALUE)
    -> what a static-call key dispatches to; `#define w(f) static_call(P##f)`
    -> a call wrapper. Inside a #define, KEY and VALUE are templates over the
    macro's parameter (`kvm_x86_##func`, `kvm_x86_ops.func`)."""
    out: list[RawRef] = []
    for m in _SCALL_SET_RE.finditer(masked):
        close = _paren_end(masked, m.end() - 1)
        if close < 0:
            continue
        inner = masked[m.end():close]
        args = [inner[a:b].strip() for a, b in c_pp.split_top(inner)]
        ki, vi = STATIC_CALL_SETTERS[m.group(1)]
        if len(args) <= max(ki, vi):
            continue
        md = macros.enclosing(m.start())
        params = (md.params or []) if md else []
        tpl = _key_template(args[ki], params)
        if not tpl:
            continue
        val = args[vi]
        stype = base = recv = fld = value = None
        cm = _NULL_CAST_MEMBER_RE.search(val)
        if cm:
            stype, fld = cm.group(1), cm.group(2)
        else:
            ch = _CHAIN_MEMBER_RE.search(val)
            if ch and ch.group(1) not in params:
                parts = _chain_parts(ch.group(1) + ch.group(2))
                base, recv, fld = parts[0], ".".join(parts[1:-1]), parts[-1]
            else:
                vid = c_pp.value_ident(val)
                if vid and vid[0] not in params and vid[0] not in _VALUE_NOISE:
                    value = vid[0]
        if fld is not None and fld in params:
            fld = "{}"
        if fld is None and value is None:
            continue
        if fld is not None and "{}" in fld and "{}" not in tpl:
            continue
        out.append(RawRef("static_call", enclosing(m.start()) or file_key, tpl, field=fld,
                          stype=stype, recv=recv, base=base, value=value, file=rel,
                          line=_line_for(starts, m.start())))
    for md in macros.defs:
        if not md.params or len(md.params) != 1:
            continue
        wm = _SCALL_WRAP_RE.fullmatch(md.body)
        if wm:
            tpl = _key_template(wm.group(1), md.params)
            if tpl and "{}" in tpl:
                out.append(RawRef("call_wrapper", file_key, md.name, field=tpl, file=rel,
                                  line=_line_for(starts, md.pos)))
    return out


def _inside_parens(text: str, pos: int, limit: int = 2000) -> bool:
    """Is `pos` inside an unclosed `(` of the current statement (a parameter
    list continuing over several lines)?"""
    depth = 0
    for i in range(pos - 1, max(-1, pos - limit), -1):
        ch = text[i]
        if ch == ")":
            depth += 1
        elif ch == "(":
            if depth == 0:
                return True
            depth -= 1
        elif ch in ";{}":
            return False
    return False


# calls whose arguments are not uses of a value (`ARRAY_SIZE(table)`)
_NON_USE_CALLS = {"ARRAY_SIZE", "sizeof", "typeof", "__typeof__", "offsetof", "sizeof_field",
                  "BUILD_BUG_ON", "BUILD_BUG_ON_ZERO", "__must_be_array", "static_assert",
                  "__same_type", "_Static_assert", "BUILD_BUG_ON_MSG"}


def _param_list(params: str) -> list:
    """Parameter names in order (None for an unnamed one)."""
    out: list = []
    depth, cur = 0, []
    if params.strip() in ("", "void"):
        return out
    for ch in params + ",":
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if ch == "," and depth == 0:
            seg = "".join(cur)
            cur = []
            fp = re.search(rf"\(\s*\*\s*({_IDENT})", seg)
            if fp:
                out.append(fp.group(1))
                continue
            ids = [t for t in re.findall(_IDENT, re.sub(r"\[[^\]]*\]", "", seg))
                   if t not in _DECL_NOISE and t != "void"]
            out.append(ids[-1] if len(ids) >= 2 else None)
            continue
        cur.append(ch)
    return out


def _receiver_arg(body: str, pos: int) -> tuple[str | None, int | None]:
    """(call name, argument index) for the argument list containing `body[pos]`."""
    depth, commas = 0, 0
    i = pos
    floor = max(0, pos - 600)
    if body[pos] == ",":
        commas, i = 1, pos - 1
    while i >= floor:
        ch = body[i]
        if ch == ")":
            depth += 1
        elif ch == "(":
            if depth == 0:
                m = re.search(rf"(->|\.)?\s*({_IDENT})\s*$", body[max(0, i - 80):i])
                if not m:
                    return None, None
                # `o->reg(f1)` / `x.reg(f1)` is a call through a member, not
                # the plain function reg(): no argument position to attribute
                return m.group(2), (None if m.group(1) else commas)
            depth -= 1
        elif ch == "," and depth == 0:
            commas += 1
        elif ch in ";{}":
            return None, None
        i -= 1
    return None, None


def _receiver(body: str, pos: int) -> str | None:
    """Name of the call whose argument list contains `body[pos]`: walk back to
    the unmatched '(' (bounded) and take the identifier before it."""
    depth = 0
    i = pos
    floor = max(0, pos - 600)
    while i >= floor:
        ch = body[i]
        if ch == ")":
            depth += 1
        elif ch == "(":
            if depth == 0:
                m = re.search(rf"({_IDENT})\s*$", body[max(0, i - 80):i])
                return m.group(1) if m else None
            depth -= 1
        elif ch in ";{}":
            return None
        i -= 1
    return None
