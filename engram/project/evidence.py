from __future__ import annotations

import hashlib
import re
from pathlib import Path

from .. import ledger

_REF_RE = re.compile(r"^(.+?):(\d+)(?:-(\d+))?$")


def capture_evidence(mcon, root: str | Path, ref: str) -> dict:
    match = _REF_RE.fullmatch(ref.strip())
    if not match:
        raise ValueError(f"invalid evidence reference {ref!r}; expected FILE:LINE or FILE:A-B")
    raw_path, first, last = match.groups()
    root = Path(root).resolve()
    rel = ledger.rel_in_root(raw_path, str(root))
    if rel is None:
        raise ValueError(f"evidence path is outside the repository: {raw_path}")
    path = root / rel
    lines = ledger._lines(str(path))
    if lines is None:
        raise ValueError(f"evidence file does not exist: {rel}")
    start, end = int(first), int(last or first)
    if start < 1 or end < start or end > len(lines):
        raise ValueError(f"evidence lines {start}-{end} outside the file {rel} ({len(lines)} lines)")
    content = "\n".join(lines[start - 1:end])
    if not any(ch.isalnum() for ch in content):
        raise ValueError(
            f"evidence {rel}:{start}-{end} has no code or text (only brackets or blank lines); "
            "cite the lines that state the fact")
    row = mcon.execute(
        "SELECT n.key, f.kind FROM nodes n JOIN files f ON f.id=n.file_id "
        "WHERE f.path=? AND n.line_start<=? AND n.line_end>=? "
        "AND n.kind NOT IN ('module','file') "
        "ORDER BY (n.line_end-n.line_start) ASC, n.key LIMIT 1",
        (rel, start, end),
    ).fetchone()
    file_row = mcon.execute("SELECT kind FROM files WHERE path=?", (rel,)).fetchone()
    kind = row["kind"] if row is not None else (file_row["kind"] if file_row else "code")
    return {
        "origin": "documentation" if kind == "doc" else kind,
        "confidence": None,
        "node_key": row["key"] if row is not None else None,
        "file_path": rel,
        "line_start": start,
        "line_end": end,
        "content_hash": hashlib.sha256(content.encode()).hexdigest(),
        "content": content,
    }
