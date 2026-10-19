"""The experience layer: the graph learns from being used.

A veteran's edge over any snapshot of a codebase is accumulated,
system-specific experience — including the tribal knowledge that never made
it into code or commits. This module gives that knowledge a durable,
structured home:

- notes       written-down lore ("partner gateway rejects >9999, that's why
              charge() splits") attached to the symbol they're about; they
              are retrieved like code but marked NOTE — recorded testimony,
              not extracted fact
- query log   every query is recorded automatically; repeated successful
              entry points become visible
- feedback    the caller (human or agent) marks a query useful / dead_end /
              corrected; corrections are the strongest signal and outrank
              ordinary passages on similar future questions
- lessons     a distilled view of all of the above for session start
"""

from __future__ import annotations

import json
import re
import time

from .ids import token_blob
from .store import Store

_SCHEMA = """
CREATE TABLE IF NOT EXISTS querylog (
  id INTEGER PRIMARY KEY,
  ts REAL NOT NULL,
  question TEXT NOT NULL,
  seeds TEXT,                        -- JSON list of node keys
  files TEXT,                        -- JSON list of passage files
  outcome TEXT                       -- NULL | useful | dead_end | corrected
);
"""


def ensure_schema(store: Store) -> None:
    if getattr(store, "readonly", False):
        return                     # readers check for the table instead
    store.conn.executescript(_SCHEMA)
    store.conn.commit()


def _has_querylog(store: Store) -> bool:
    return store.conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='querylog'"
    ).fetchone() is not None


# -- query log -----------------------------------------------------------------
def log_query(store: Store, question: str, seeds: list[str],
              files: list[str]) -> int:
    row = (time.time(), question, json.dumps(seeds), json.dumps(files))
    if getattr(store, "readonly", False):
        return _log_query_side(store.db_path, row)
    ensure_schema(store)
    cur = store.conn.execute(
        "INSERT INTO querylog(ts, question, seeds, files) VALUES(?,?,?,?)", row)
    store.conn.commit()
    return cur.lastrowid


def _log_query_side(db_path, row: tuple) -> int:
    """Readonly store: the querylog insert goes through its own short-lived
    read-write connection, best-effort (0 when it cannot be recorded). It is
    not checkpointed on close, so the row stays in the -wal file and the main
    map file is untouched until the next build."""
    import os
    import sqlite3
    import stat
    try:
        con = sqlite3.connect(str(db_path), timeout=2)
        try:
            cfg = getattr(sqlite3, "SQLITE_DBCONFIG_NO_CKPT_ON_CLOSE", None)
            if cfg is not None:
                con.setconfig(cfg, True)
            con.executescript(_SCHEMA)
            cur = con.execute(
                "INSERT INTO querylog(ts, question, seeds, files) VALUES(?,?,?,?)", row)
            con.commit()
            rid = cur.lastrowid
        finally:
            con.close()
        for suffix in ("-wal", "-shm"):    # questions are private like the map
            try:
                os.chmod(f"{db_path}{suffix}", stat.S_IRUSR | stat.S_IWUSR)
            except OSError:
                pass
        return rid
    except (sqlite3.Error, OSError):
        return 0


def set_outcome(store: Store, outcome: str, query_id: int | None = None) -> dict | None:
    """Mark a logged query (default: the most recent one)."""
    ensure_schema(store)
    if query_id is None:
        row = store.conn.execute(
            "SELECT id FROM querylog ORDER BY id DESC LIMIT 1").fetchone()
        if row is None:
            return None
        query_id = row["id"]
    store.conn.execute("UPDATE querylog SET outcome=? WHERE id=?",
                       (outcome, query_id))
    store.conn.commit()
    row = store.conn.execute("SELECT * FROM querylog WHERE id=?", (query_id,)).fetchone()
    return dict(row) if row else None


# -- notes ----------------------------------------------------------------------
_ABOUT_RE = re.compile(r"^(?:NOTE|CORRECTION) \([^,)]*, about ([^)]*)\):")


def about_of(body: str) -> str:
    """The node key a stored note/correction body names ('' if corpus-level)."""
    m = _ABOUT_RE.match(body)
    return m.group(1) if m else ""


def insert_lore(store: Store, nid: int | None, file_id: int, body: str,
                kind: str, about: str = "", line_start: int = 0,
                line_end: int = 0) -> int:
    """Store one note/correction chunk and index it (shared by add_note and
    the rebuild that re-attaches lore, so both index it identically)."""
    cur = store.conn.execute(
        "INSERT INTO chunks(node_id, file_id, line_start, line_end, text, kind) "
        "VALUES(?,?,?,?,?,?)", (nid, file_id, line_start, line_end, body, kind))
    cid = cur.lastrowid
    store.conn.execute(
        "INSERT INTO chunk_fts(rowid, text, tokens) VALUES(?,?,?)",
        (cid, body, token_blob(body, about or "")))
    return cid


def _resolve_about(store: Store, about: str) -> int:
    """Exact resolution only: a note must land on the symbol it is about.
    Fuzzy, ambiguous or unknown names are refused with candidates."""
    from .names import resolve
    from .retrieve import _query_terms

    def fuzzy(q: str) -> int | None:
        hits = store.search_nodes(_query_terms(q), limit=8)
        return hits[0][0] if hits else None

    res = resolve(store, about, fuzzy=fuzzy)
    if res is not None and res.how != "fuzzy" and not res.others:
        return res.nid
    if res is None:
        raise ValueError(f"--about {about!r}: nothing in the map has that name or key")
    if res.how == "fuzzy":
        cand = [res.nid] + [n for n, _s in store.search_nodes(_query_terms(about), limit=8)]
        why = "nothing is named that exactly; closest"
    else:
        cand = [res.nid] + list(res.others)
        why = f"{len(res.others) + 1} nodes share that name"
    seen: list[int] = []
    for n in cand:
        if n not in seen:
            seen.append(n)
    rows = store.get_nodes(seen[:5])
    keys = [rows[n]["key"] for n in seen[:5] if n in rows]
    raise ValueError(f"--about {about!r}: {why}: {', '.join(keys)} "
                     f"— pass one of these keys")


def add_note(store: Store, text: str, about: str | None = None,
             kind: str = "note") -> str:
    """Attach lore to the graph. kind: note | correction.

    Returns the node key the note landed on ('' if corpus-level). Raises
    ValueError when `about` does not name exactly one node."""
    ensure_schema(store)
    nid = None
    key = ""
    file_id = None
    if about:
        nid = _resolve_about(store, about)
        row = store.get_nodes([nid])[nid]
        key = row["key"]
        file_id = row["file_id"]
    if file_id is None:
        # corpus-level note: park it on any file so the FK holds
        row = store.conn.execute("SELECT id FROM files ORDER BY id LIMIT 1").fetchone()
        if row is None:
            raise RuntimeError("empty graph — build first")
        file_id = row["id"]
    stamp = time.strftime("%Y-%m-%d")
    label = "CORRECTION" if kind == "correction" else "NOTE"
    body = f"{label} ({stamp}{', about ' + key if key else ''}): {text}"
    insert_lore(store, nid, file_id, body, kind, about or "")
    store.conn.commit()
    return key


# -- lessons --------------------------------------------------------------------
def lessons(store: Store, limit: int = 12) -> str:
    ensure_schema(store)
    out: list[str] = ["# lessons (experience layer)"]

    rows = store.conn.execute(
        "SELECT text FROM chunks WHERE kind='correction' "
        "ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    if rows:
        out.append("\ncorrections (ground truth that overrode the graph):")
        out.extend(f"  {r['text']}" for r in rows)

    rows = store.conn.execute(
        "SELECT text FROM chunks WHERE kind='note' ORDER BY id DESC LIMIT ?",
        (limit,)).fetchall()
    if rows:
        out.append("\nnotes (recorded lore):")
        out.extend(f"  {r['text']}" for r in rows)

    # entry points that repeatedly answered useful queries
    from collections import Counter
    hits: Counter = Counter()
    dead: list[str] = []
    logged = _has_querylog(store)
    for r in (store.conn.execute("SELECT question, seeds, outcome FROM querylog")
              if logged else []):
        if r["outcome"] == "useful" and r["seeds"]:
            for s in json.loads(r["seeds"])[:3]:
                hits[s] += 1
        elif r["outcome"] == "dead_end":
            dead.append(r["question"])
    if hits:
        out.append("\npreferred entry points (answered useful queries):")
        out.extend(f"  {k}  ({n}x)" for k, n in hits.most_common(8))
    if dead:
        out.append("\nknown dead ends (don't re-derive):")
        out.extend(f"  {q}" for q in dead[-6:])

    n_q = (store.conn.execute("SELECT COUNT(*) c FROM querylog").fetchone()["c"]
           if logged else 0)
    out.append(f"\n({n_q} queries logged)")
    return "\n".join(out)
