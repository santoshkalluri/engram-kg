"""Shared extraction contracts.

An extractor consumes one file and produces nodes, resolved intra-file edges,
text chunks, and *raw* cross-file references (calls, imports, doc links) that
the linker resolves later with corpus-wide knowledge. Extractors never guess
across files.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..store import ChunkRec, EdgeRec, NodeRec


@dataclass
class RawCall:
    """An unresolved call site: ``receiver.name(...)`` or ``name(...)``."""
    caller_key: str
    name: str                       # callee symbol name
    module: str | None = None       # dotted module path if receiver is an imported module
    cls: str | None = None          # receiver class name if statically known
    file: str = ""
    line: int = 0
    guarded: bool = False           # call site sits inside a try: body — the
                                    # callee's failure may not propagate
    ref: bool = False               # referenced, not called: passed as a callback,
                                    # stored in a table (linked as `registers`)
    via_table: bool = False         # C `table[i](...)`: any table entry may run
    arity: int | None = None        # argument count at the call site, when known
    expands: bool = False           # made by a macro's expansion (linked as `expands`)
    ambiguous: bool = False         # one of several alternatives (try/except imports)
    cls_module: str | None = None   # module the receiver's class was imported from
    guard: bool = False             # a modifier invocation (linked as `guarded_by`)
    fallback: bool = False          # bare-name guess, dropped if a typed link is found
    types: list | None = None       # Solidity `using for`: [receiver type, arg types...]
    target: str | None = None       # C: the exact node key meant (one #define of several)
    bare: bool = False              # AST-certain plain `f()` (no receiver): set only by
                                    # extractors that can tell it from `x.f()`


@dataclass
class RawImport:
    file: str                       # importing file (repo-relative)
    module: str                     # dotted module path as written
    symbol: str | None = None       # from X import symbol
    alias: str | None = None
    line: int = 0
    relative_level: int = 0         # from ..x import y -> 2
    reexport: list | None = None    # JS/TS `export ... from`: [[name, exported as], ...];
                                    # [["*", "*"]] for `export * from` (barrel files)


@dataclass
class RawLink:
    """A doc link / code reference found in a document."""
    src_key: str
    target: str                     # path, anchor, URL, or bare symbol name
    kind: str                       # path | url | symbol | wikilink
    file: str = ""
    line: int = 0


@dataclass
class RawRef:
    """Indirect-call facts (function pointers, callbacks, dispatch tables).

    kind = "register"  `src_key` stores a pointer to function `name`, in slot
                       `field` of struct type `stype` when known
                       (`.change = route4_change` inside `struct tcf_proto_ops
                       cls_route4_ops = {...}`); field None = positional /
                       address-taken with no slot name.
    kind = "fnarg"     `src_key` passes `name` (a function or an ops-table
                       variable) as an argument to call `recv(...)`.
    kind = "dispatch"  `src_key` calls through slot `field` (`ops->change(...)`);
                       `prev` is the member hop before it (`ops`), if any.
    kind = "member"    struct `stype` has member `field` of pointer type `name`
                       (lets the linker narrow `x->ops->change(` to the struct
                       types an `ops` member can point to).
    """
    kind: str
    src_key: str
    name: str
    field: str | None = None
    stype: str | None = None
    prev: str | None = None
    recv: str | None = None
    file: str = ""
    line: int = 0
    arity: int | None = None        # dispatch: argument count at the call site
    # C receiver chains (register / dispatch / slotcopy): `stype` is the
    # declared type of the chain's root variable and `recv` the member hops
    # after it (`vcpu->arch.cb`: stype kvm_vcpu, recv "arch", field cb);
    # `base` names the root when it is not a local (a global: its type is
    # looked up at link time)
    base: str | None = None
    value: str | None = None        # static_call: function a key is set to
    table: str | None = None        # register/dispatch through a function-pointer ARRAY
    wrap: str | None = None         # dispatch `wrap(name)(...)`: static_call / wrapper macro
    alt: bool = False               # from a config-alternative macro definition
    extra: dict | None = None       # slotcopy: the source chain {stype, recv, base}
    # further kinds (C):
    #   "slotcopy"     `a->f = b->g;`: slot f (of a's chain) takes slot g's targets
    #   "gvar"         file-scope `struct stype name`: global variable type
    #   "static_call"  `static_call_update(KEY, VALUE)` / DEFINE/DECLARE_STATIC_CALL,
    #                  possibly a template inside a #define (`kvm_x86_{}`)
    #   "call_wrapper" `#define name(f) static_call(PREFIX##f)`: field = key template


@dataclass
class Extraction:
    nodes: list[NodeRec] = field(default_factory=list)
    edges: list[EdgeRec] = field(default_factory=list)
    chunks: list[ChunkRec] = field(default_factory=list)
    raw_calls: list[RawCall] = field(default_factory=list)
    raw_imports: list[RawImport] = field(default_factory=list)
    raw_links: list[RawLink] = field(default_factory=list)
    raw_refs: list[RawRef] = field(default_factory=list)


MAX_CHUNK_LINES = 80


def make_chunks(node_key: str | None, rel: str, lines: list[str],
                start: int, end: int) -> list[ChunkRec]:
    """Slice lines[start-1:end] (1-indexed, inclusive) into bounded chunks."""
    out: list[ChunkRec] = []
    lo = start
    while lo <= end:
        hi = min(lo + MAX_CHUNK_LINES - 1, end)
        text = "\n".join(lines[lo - 1:hi])
        if text.strip():
            out.append(ChunkRec(node_key, rel, lo, hi, text))
        lo = hi + 1
    return out
