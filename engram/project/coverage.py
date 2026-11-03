from __future__ import annotations

import json
import sqlite3
from collections import deque
from pathlib import Path

from .. import ledger


def _resolve_subject(store, subject: str) -> set[int]:
    return {row["id"] for row in ledger.resolve(store.conn, subject)}


def _modeled_ids(store, ledger_db: Path) -> set[int]:
    if not Path(ledger_db).exists():
        return set()
    con = sqlite3.connect(f"file:{Path(ledger_db)}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    modeled: set[int] = set()
    try:
        tables = {r["name"] for r in con.execute(
            "SELECT name FROM sqlite_master WHERE type='table'")}
        if "model_claims" in tables:
            for row in con.execute("SELECT about FROM model_claims WHERE kind!='purpose'"):
                modeled |= _resolve_subject(store, row["about"])
        if "model_gaps" in tables:
            for row in con.execute("SELECT about FROM model_gaps"):
                modeled |= _resolve_subject(store, row["about"])
        if "entries" in tables:
            for row in con.execute("SELECT about_keys FROM entries"):
                for key in json.loads(row["about_keys"] or "[]"):
                    node = store.conn.execute("SELECT id FROM nodes WHERE key=?", (key,)).fetchone()
                    if node is not None:
                        modeled.add(node["id"])
    finally:
        con.close()
    expanded = set(modeled)
    queue = deque(modeled)
    while queue:
        src = queue.popleft()
        for row in store.conn.execute("SELECT dst FROM edges WHERE src=? AND relation='contains'", (src,)):
            if row["dst"] not in expanded:
                expanded.add(row["dst"])
                queue.append(row["dst"])
    return expanded


def _seen_ranges(con, root: str) -> dict[str, list[tuple[int, int]]]:
    if con is None:
        return {}
    tables = {r["name"] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if "seen" not in tables:
        return {}
    hashes: dict[str, str | None] = {}
    seen: dict[str, list[tuple[int, int]]] = {}
    for row in con.execute("SELECT file, line_start, line_end, file_hash FROM seen"):
        if row["file"] not in hashes:
            hashes[row["file"]] = ledger._file_hash(f"{root}/{row['file']}")
        if row["file_hash"] and row["file_hash"] != hashes[row["file"]]:
            continue
        seen.setdefault(row["file"], []).append((row["line_start"], row["line_end"]))
    return seen


def unmodeled(store, ledger_db: Path, limit: int = 8) -> tuple[list[dict], int]:
    modeled = _modeled_ids(store, Path(ledger_db))
    rows = store.conn.execute(
        f"SELECT n.id, n.key, n.name, n.kind, n.line_start, n.line_end, n.meta, f.path "
        f"FROM nodes n JOIN files f ON f.id=n.file_id "
        f"WHERE n.kind IN ({','.join('?' * len(ledger.CALLABLE_KINDS))}) "
        "AND (n.meta IS NULL OR n.meta NOT LIKE '%\"declaration\": true%')",
        ledger.CALLABLE_KINDS).fetchall()
    con = None
    if Path(ledger_db).exists():
        con = sqlite3.connect(f"file:{Path(ledger_db)}?mode=ro", uri=True)
        con.row_factory = sqlite3.Row
    try:
        root = store.get_meta("root") or str(store.db_path.parent.parent)
        seen = _seen_ranges(con, root)
        records = []
        for row in rows:
            if row["id"] in modeled:
                continue
            callers = store.conn.execute(
                "SELECT COUNT(*) c FROM edges WHERE dst=? AND relation='calls'", (row["id"],)).fetchone()["c"]
            entrypoint = bool(row["meta"] and '"entrypoint"' in row["meta"])
            production = not set(row["path"].split("/")) & {"bench", "tests", "fixture", "fixtures"}
            is_seen = any(a <= (row["line_end"] or row["line_start"]) and row["line_start"] <= b
                          for a, b in seen.get(row["path"], ()))
            observed = bool(row["meta"] and '"observed_calls"' in row["meta"])
            score = (30 * entrypoint + 20 * production + min(15, callers)
                     + 10 * (not is_seen) + 5 * (not observed))
            reasons = []
            if entrypoint:
                reasons.append("entry point +30")
            if production:
                reasons.append("production path +20")
            if callers:
                reasons.append(f"{callers} direct callers +{min(15, callers)}")
            if not is_seen:
                reasons.append("never displayed +10")
            if not observed:
                reasons.append("no runtime observation +5")
            records.append({
                "id": row["key"], "key": row["key"], "name": row["name"],
                "kind": row["kind"], "path": row["path"],
                "line_start": row["line_start"], "line_end": row["line_end"],
                "category": "production" if production else "development",
                "priority": score, "reasons": reasons, "callers": callers,
            })
    finally:
        if con is not None:
            con.close()
    records.sort(key=lambda item: (-item["priority"], item["key"]))
    return records[:max(1, min(int(limit), 100))], len(records)
