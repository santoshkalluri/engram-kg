from __future__ import annotations

import json
import sqlite3
from collections import deque
from pathlib import Path

from .. import ledger

# directories that hold tests, examples and tooling, not the shipped program
DEV_DIRS = frozenset({"bench", "tests", "test", "t", "fixture", "fixtures",
                      "regress", "unittests", "testdata",
                      "examples", "example", "demos", "demo", "fuzz"})
# directories that hold somebody else's code, shipped along
VENDORED_DIRS = frozenset({"deps", "vendor", "vendored", "third_party", "third-party",
                           "thirdparty", "node_modules"})
# a variable that stores at least this many functions is a dispatch table
MIN_TABLE_HANDLERS = 3
_PATH_POINTS = {"production": 20, "vendored": 10, "development": 0}


def path_category(path: str | None) -> str:
    """production (the project's own shipped code) | vendored | development."""
    parts = set((path or "").replace("\\", "/").split("/"))
    if parts & DEV_DIRS:
        return "development"
    if parts & VENDORED_DIRS:
        return "vendored"
    return "production"


def is_development(path: str | None) -> bool:
    return path_category(path) == "development"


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


# how far to walk from an entry point when asking "how much does it start?"
REACH_CAP = 150
# above this many entry points (a kernel map) the walk is skipped: too slow
REACH_MAX_ENTRIES = 2000
_REACH_RELS = ("calls", "calls_slot", "may_call", "decl_of", "registers")


def entry_reach(store, node_id: int, cap: int = REACH_CAP,
                shared_above: int | None = None, _callers: dict | None = None) -> int:
    """How many nodes an entry point leads to (calls, table dispatch, callbacks
    and prototypes followed), counted up to `cap`. Separates the program's real
    `main` from a five-line stub `main` next to it.

    With `shared_above`, functions that more than that many callers share
    (logging, allocation, string helpers) are neither counted nor walked
    through: what is left is the code specific to this path. Without it nearly
    every function in a connected codebase "leads to" everything."""
    visited = {node_id}
    queue = deque([node_id])
    marks = ",".join("?" * len(_REACH_RELS))
    callers = _callers if _callers is not None else {}

    def shared(dst: int) -> bool:
        if dst not in callers:
            callers[dst] = store.conn.execute(
                "SELECT COUNT(*) c FROM edges WHERE dst=? AND relation='calls'", (dst,)).fetchone()["c"]
        return callers[dst] > shared_above

    while queue and len(visited) <= cap:
        src = queue.popleft()
        for row in store.conn.execute(
                f"SELECT dst FROM edges WHERE src=? AND relation IN ({marks})", (src, *_REACH_RELS)):
            dst = row["dst"]
            if dst in visited or (shared_above is not None and shared(dst)):
                continue
            visited.add(dst)
            queue.append(dst)
            if len(visited) > cap:
                break
    return min(cap, len(visited) - 1)


def reach_points(reach: int) -> int:
    return min(9, reach // 15)


def rank_unmodeled(store, ledger_db: Path, modeled: set[int] | None = None,
                   keep_ids: bool = False) -> list[dict]:
    """Every subject no claim or gap covers yet, most worth understanding first.

    Order: where the program starts, then the tables outside requests are routed
    through, then functions only reached through a table or callback, then the
    rest by how many callers they have. Own code before vendored code before
    tests and examples."""
    if modeled is None:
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

        def was_seen(row) -> bool:
            return any(a <= (row["line_end"] or row["line_start"]) and row["line_start"] <= b
                       for a, b in seen.get(row["path"], ()))

        def path_reason(category: str) -> list[str]:
            points = _PATH_POINTS[category]
            return [f"{category} path +{points}"] if points else []

        # functions stored in a table or handed over as a callback: something
        # outside this code path decides when they run. A table in another file
        # names the header prototype, so follow it to the function body.
        registered = {r["dst"] for r in store.conn.execute(
            "SELECT DISTINCT dst FROM edges WHERE relation='registers'")}
        registered |= {r["dst"] for r in store.conn.execute(
            "SELECT DISTINCT d.dst FROM edges d JOIN edges r ON r.dst=d.src "
            "WHERE d.relation='decl_of' AND r.relation='registers'")}
        entry_count = sum(1 for row in rows if row["meta"] and '"entrypoint"' in row["meta"])
        walk_entries = entry_count <= REACH_MAX_ENTRIES
        records = []
        # one row per dispatch table, so the question "does outside data reach
        # this table?" is asked once, not once per handler
        holder_skip = (*ledger.CALLABLE_KINDS, "module", "file")
        tables = store.conn.execute(
            f"SELECT n.id, n.key, n.name, n.kind, n.line_start, n.line_end, f.path, "
            f"COUNT(DISTINCT e.dst) handlers "
            f"FROM edges e JOIN nodes n ON n.id=e.src JOIN files f ON f.id=n.file_id "
            f"WHERE e.relation='registers' AND n.line_start IS NOT NULL "
            f"AND n.kind NOT IN ({','.join('?' * len(holder_skip))}) "
            f"GROUP BY n.id HAVING COUNT(DISTINCT e.dst)>=?",
            (*holder_skip, MIN_TABLE_HANDLERS)).fetchall()
        for row in tables:
            if row["id"] in modeled:
                continue
            category = path_category(row["path"])
            is_seen = was_seen(row)
            handlers = row["handlers"]
            score = 25 + min(9, handlers) + _PATH_POINTS[category] + 10 * (not is_seen)
            reasons = ["dispatch table +25", f"{handlers} handlers +{min(9, handlers)}",
                       *path_reason(category)]
            if not is_seen:
                reasons.append("never displayed +10")
            records.append({
                "_nid": row["id"],
                "id": row["key"], "key": row["key"], "name": row["name"],
                "kind": row["kind"], "path": row["path"],
                "line_start": row["line_start"], "line_end": row["line_end"],
                "category": category,
                "priority": score, "reasons": reasons, "callers": 0,
                "handlers": handlers,
            })
        for row in rows:
            if row["id"] in modeled:
                continue
            callers = store.conn.execute(
                "SELECT COUNT(*) c FROM edges WHERE dst=? AND relation='calls'", (row["id"],)).fetchone()["c"]
            entrypoint = bool(row["meta"] and '"entrypoint"' in row["meta"])
            category = path_category(row["path"])
            is_seen = was_seen(row)
            observed = bool(row["meta"] and '"observed_calls"' in row["meta"])
            indirect = row["id"] in registered
            # the indirect bonus replaces the caller count, it does not add to
            # it: a helper with 30 callers that is also passed as a callback
            # once is still a helper and must not outrank `main`
            arrival = 20 if indirect else min(15, callers)
            started = entry_reach(store, row["id"]) if entrypoint and walk_entries else 0
            score = (30 * entrypoint + reach_points(started) + arrival + _PATH_POINTS[category]
                     + 10 * (not is_seen) + 5 * (not observed))
            reasons = []
            if entrypoint:
                reasons.append("entry point +30")
            if reach_points(started):
                more = "+" if started >= REACH_CAP else ""
                reasons.append(f"starts {started}{more} functions +{reach_points(started)}")
            if indirect:
                reasons.append("reached through a table or callback +20")
            reasons.extend(path_reason(category))
            if callers and not indirect:
                reasons.append(f"{callers} direct callers +{min(15, callers)}")
            if not is_seen:
                reasons.append("never displayed +10")
            if not observed:
                reasons.append("no runtime observation +5")
            records.append({
                "_nid": row["id"],
                "id": row["key"], "key": row["key"], "name": row["name"],
                "kind": row["kind"], "path": row["path"],
                "line_start": row["line_start"], "line_end": row["line_end"],
                "category": category,
                "priority": score, "reasons": reasons, "callers": callers,
            })
    finally:
        if con is not None:
            con.close()
    records.sort(key=lambda item: (-item["priority"], item["key"]))
    if not keep_ids:
        for record in records:
            del record["_nid"]
    return records


def order_unmodeled(store, ledger_db: Path) -> tuple[list[dict], int]:
    """(every unmodeled subject, how many of them are next steps).

    Next steps — subjects one step from something already understood — come
    first; the rest keeps the front-door-first ranking. With nothing understood
    yet there are no next steps and the ranking alone decides."""
    from .frontier import next_steps
    modeled = _modeled_ids(store, Path(ledger_db))
    records = rank_unmodeled(store, ledger_db, modeled, keep_ids=True)
    steps = next_steps(store, Path(ledger_db), modeled, records)
    taken = {record["key"] for record in steps}
    ordered = steps + [record for record in records if record["key"] not in taken]
    for record in ordered:
        del record["_nid"]
    return ordered, len(steps)


def unmodeled(store, ledger_db: Path, limit: int = 8) -> tuple[list[dict], int]:
    records, _steps = order_unmodeled(store, ledger_db)
    return records[:max(1, min(int(limit), 100))], len(records)
