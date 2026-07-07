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
    store.conn.executescript(_SCHEMA)
    store.conn.commit()


# -- query log -----------------------------------------------------------------
def log_query(store: Store, question: str, seeds: list[str],
              files: list[str]) -> int:
    ensure_schema(store)
    cur = store.conn.execute(
        "INSERT INTO querylog(ts, question, seeds, files) VALUES(?,?,?,?)",
        (time.time(), question, json.dumps(seeds), json.dumps(files)))
    store.conn.commit()
    return cur.lastrowid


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
def add_note(store: Store, text: str, about: str | None = None,
             kind: str = "note") -> str:
    """Attach lore to the graph. kind: note | correction.

    Returns the node key the note landed on ('' if corpus-level)."""
    ensure_schema(store)
    nid = None
    key = ""
    file_id = None
    if about:
        from .retrieve import Retriever
        nid = Retriever(store)._best_node(about)
        if nid is not None:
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
    cur = store.conn.execute(
        "INSERT INTO chunks(node_id, file_id, line_start, line_end, text, kind) "
        "VALUES(?,?,?,?,?,?)", (nid, file_id, 0, 0, body, kind))
    cid = cur.lastrowid
    store.conn.execute(
        "INSERT INTO chunk_fts(rowid, text, tokens) VALUES(?,?,?)",
        (cid, body, token_blob(body, about or "")))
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
    for r in store.conn.execute("SELECT question, seeds, outcome FROM querylog"):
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

    n_q = store.conn.execute("SELECT COUNT(*) c FROM querylog").fetchone()["c"]
    out.append(f"\n({n_q} queries logged)")
    return "\n".join(out)
