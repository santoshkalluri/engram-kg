"""Written-down invariants: HACK/FIXME/DO-NOT comments extracted as
first-class caution chunks attached to the enclosing symbol. Deterministic;
comment-prefixed lines only, so prose in docs never triggers it."""

from __future__ import annotations

import re

from .store import ChunkRec, NodeRec

_MARKER = (r"(TODO|FIXME|HACK|XXX|WARNING|CAUTION|WORKAROUND|GOTCHA|"
           r"DO NOT|DON'T|MUST NOT|INVARIANT|SAFETY|THREAD-?SAFETY|NB)")
_CAUTION_RE = re.compile(
    r"(?:#|//|/\*|\*|--|<!--|;)\s*[^a-z]*\b" + _MARKER + r"\b(.{0,160})",
    re.IGNORECASE)
MAX_PER_FILE = 20


def extract_cautions(rel: str, text: str, nodes: list[NodeRec]) -> list[ChunkRec]:
    spans = [(n.line_start or 0, n.line_end or 0, n.key)
             for n in nodes if n.line_start and n.line_end]
    out: list[ChunkRec] = []
    for i, line in enumerate(text.splitlines(), 1):
        m = _CAUTION_RE.search(line)
        if not m:
            continue
        # marker inside a string literal (quote parity is odd before the
        # match) is data, not a comment — e.g. a tool that parses "# FIXME:"
        prefix = line[:m.start()]
        if prefix.count('"') % 2 == 1 or prefix.count("'") % 2 == 1:
            continue
        marker = m.group(1).upper().replace("'", "").replace(" ", "_")
        rest = m.group(2).strip(" :*-/") or line.strip()[:160]
        # deepest enclosing symbol: smallest span containing the line; ties go
        # to the later node, which is always the more specific one (extractors
        # emit the file/module node first, then symbols)
        owner = None
        best = 1 << 30
        for lo, hi, key in spans:
            if lo <= i <= hi and (hi - lo) <= best:
                best = hi - lo
                owner = key
        out.append(ChunkRec(owner, rel, i, i,
                            f"CAUTION({marker}) {rel}:{i}: {rest}", kind="caution"))
        if len(out) >= MAX_PER_FILE:
            break
    return out
