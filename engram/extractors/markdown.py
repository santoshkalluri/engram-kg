"""Deterministic document extraction — no LLM required.

Markdown/RST/plain text becomes a section tree: one node per heading, chunks
per section body, plus raw links (relative paths, wikilinks, and inline-code
symbol mentions) for the linker to resolve against the code graph.
"""

from __future__ import annotations

import re

from ..ids import anchor_slug, node_key
from ..store import EdgeRec, NodeRec
from .base import Extraction, RawLink, make_chunks

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_LINK_RE = re.compile(r"\[([^\]]*)\]\(([^)\s]+)[^)]*\)")
_WIKILINK_RE = re.compile(r"\[\[([^\]|#]+)(?:#[^\]|]*)?(?:\|[^\]]*)?\]\]")
_CODEREF_RE = re.compile(r"`([A-Za-z_][A-Za-z0-9_.]{2,60})(?:\(\))?`")
_RST_HEADING_RE = re.compile(r"^([=\-~^\"'`#*+.]){3,}\s*$")


def _sections_markdown(lines: list[str]) -> list[tuple[int, str, int, int]]:
    """Returns (level, title, start_line, end_line) 1-indexed inclusive."""
    heads: list[tuple[int, str, int]] = []
    in_fence = False
    for i, line in enumerate(lines, 1):
        if line.lstrip().startswith(("```", "~~~")):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        m = _HEADING_RE.match(line)
        if m:
            heads.append((len(m.group(1)), m.group(2), i))
    out = []
    for idx, (lvl, title, start) in enumerate(heads):
        end = len(lines)
        for lvl2, _t2, s2 in heads[idx + 1:]:
            if lvl2 <= lvl:
                end = s2 - 1
                break
        out.append((lvl, title, start, end))
    return out


def _sections_rst(lines: list[str]) -> list[tuple[int, str, int, int]]:
    heads: list[tuple[int, str, int]] = []
    seen_chars: dict[str, int] = {}
    for i in range(1, len(lines)):
        line, prev = lines[i], lines[i - 1]
        if _RST_HEADING_RE.match(line) and prev.strip() and len(line.strip()) >= len(prev.strip()):
            ch = line.strip()[0]
            lvl = seen_chars.setdefault(ch, len(seen_chars) + 1)
            heads.append((lvl, prev.strip(), i))  # heading text is on line i (1-indexed: i)
    out = []
    for idx, (lvl, title, start) in enumerate(heads):
        end = len(lines)
        for lvl2, _t2, s2 in heads[idx + 1:]:
            if lvl2 <= lvl:
                end = s2 - 1
                break
        out.append((lvl, title, start, end))
    return out


def extract(rel: str, text: str, lang: str) -> Extraction:
    ex = Extraction()
    lines = text.splitlines()
    fname = rel.rsplit("/", 1)[-1]
    file_key = node_key(rel)
    ex.nodes.append(NodeRec(file_key, fname, "document", rel, 1, len(lines)))

    sections = _sections_markdown(lines) if lang == "markdown" else (
        _sections_rst(lines) if lang == "rst" else [])

    if not sections:
        ex.chunks.extend(make_chunks(file_key, rel, lines, 1, len(lines)))
    else:
        # preamble before first heading
        first = sections[0][2]
        if first > 1:
            ex.chunks.extend(make_chunks(file_key, rel, lines, 1, first - 1))

    stack: list[tuple[int, str]] = []  # (level, key)
    seen_slugs: dict[str, int] = {}
    for lvl, title, start, end in sections:
        slug = anchor_slug(title)
        n = seen_slugs.get(slug, 0)
        seen_slugs[slug] = n + 1
        if n:
            slug = f"{slug}-{n}"
        key = node_key(rel, anchor=slug)
        ex.nodes.append(NodeRec(key, title, "section", rel, start, end))
        while stack and stack[-1][0] >= lvl:
            stack.pop()
        parent = stack[-1][1] if stack else file_key
        ex.edges.append(EdgeRec(parent, key, "contains", "EXTRACTED", 1.0, 1.0, rel, start))
        stack.append((lvl, key))
        ex.chunks.extend(make_chunks(key, rel, lines, start, end))

    # links & symbol mentions, attributed to the enclosing section
    def _owner(line_no: int) -> str:
        best = file_key
        for lvl, title, start, end in sections:
            if start <= line_no <= end:
                slug = anchor_slug(title)
                best = node_key(rel, anchor=slug)
        return best

    in_fence = False
    for i, line in enumerate(lines, 1):
        if line.lstrip().startswith(("```", "~~~")):
            in_fence = not in_fence
            continue
        for m in _LINK_RE.finditer(line):
            target = m.group(2)
            if target.startswith(("http://", "https://")):
                ex.raw_links.append(RawLink(_owner(i), target, "url", rel, i))
            elif not target.startswith(("#", "mailto:")):
                ex.raw_links.append(RawLink(_owner(i), target.split("#")[0], "path", rel, i))
        for m in _WIKILINK_RE.finditer(line):
            ex.raw_links.append(RawLink(_owner(i), m.group(1).strip(), "wikilink", rel, i))
        if not in_fence:
            for m in _CODEREF_RE.finditer(line):
                sym = m.group(1)
                if "." in sym or "_" in sym or (sym[:1].isupper() and sym[1:2].islower()):
                    ex.raw_links.append(RawLink(_owner(i), sym, "symbol", rel, i))
    return ex
