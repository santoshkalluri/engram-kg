"""Next steps: the subjects one step away from what the model already holds.

A flat, score-sorted list of every unmodeled function does not read like a
codebase: related things are scattered and the list is thousands long. Once
anything is understood, the useful question is "what does that lead to?" —
the functions it calls, the callbacks it hands over, the table it dispatches
through, and (once the table is understood) the table's handlers.
"""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path

from .. import ledger
from .coverage import MIN_TABLE_HANDLERS, REACH_CAP, _PATH_POINTS, entry_reach

# how a next step hangs off something understood, and what that is worth
_CALLED = (10, "called by")
_DISPATCHED = (15, "dispatched by")
_CALLBACK = (15, "callback handed over by")
_HANDLER = (15, "handler in table")
_TABLE = (25, "table used by")
# a call that could land in more places than this says little about each one
MANY_TARGETS = 8
_HOLDER_SKIP = (*ledger.CALLABLE_KINDS, "module", "file")
_IDENT_RE = re.compile(r"[A-Za-z_]\w*")


# a function with more callers than this is a shared helper, not part of a path
SHARED_ABOVE = 10


def lead_points(leads: int) -> int:
    """Where a step goes matters more than how it is reached."""
    return min(15, leads // 5)


def _specific_points(callers: int) -> int:
    return 6 if callers <= 1 else 4 if callers <= 3 else 2 if callers <= 10 else 0


def _last_subject_ids(store, ledger_db: Path) -> set[int]:
    """Graph nodes of the most recently recorded claim or gap."""
    if not Path(ledger_db).exists():
        return set()
    con = sqlite3.connect(f"file:{Path(ledger_db)}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        tables = {r["name"] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        latest: tuple[float, str] | None = None
        if "model_claims" in tables:
            row = con.execute("SELECT about, updated_at FROM model_claims WHERE kind!='purpose' "
                              "ORDER BY updated_at DESC, id DESC LIMIT 1").fetchone()
            if row is not None:
                latest = (row["updated_at"], row["about"])
        if "model_gaps" in tables:
            row = con.execute("SELECT about, updated_at FROM model_gaps "
                              "ORDER BY updated_at DESC, id DESC LIMIT 1").fetchone()
            if row is not None and (latest is None or row["updated_at"] > latest[0]):
                latest = (row["updated_at"], row["about"])
    finally:
        con.close()
    if latest is None:
        return set()
    return {row["id"] for row in ledger.resolve(store.conn, latest[1])}


def next_steps(store, ledger_db: Path, modeled: set[int], records: list[dict]) -> list[dict]:
    """The unmodeled `records` one step from the `modeled` nodes, best first.

    Each returned record is a copy carrying `step`="frontier", `via` (the
    understood subject it hangs off), `link` (how) and its own priority."""
    if not modeled:
        return []
    conn = store.conn
    by_id = {record["_nid"]: record for record in records}
    open_tables = {record["_nid"] for record in records if record.get("handlers")}
    kinds: dict[int, str] = {}

    def kind(node_id: int) -> str:
        if node_id not in kinds:
            row = conn.execute("SELECT kind FROM nodes WHERE id=?", (node_id,)).fetchone()
            kinds[node_id] = row["kind"] if row else ""
        return kinds[node_id]

    def bodies(node_id: int) -> list[int]:
        """A prototype stands for its function body, a macro for what it
        expands to (`#define open_libs(L) open_selected(L, ~0)`)."""
        found, todo, seen_ids = [], [(node_id, 0)], {node_id}
        while todo:
            current, depth = todo.pop()
            relations = ("decl_of", "expands") if kind(current) == "macro" else ("decl_of",)
            rows = conn.execute(
                f"SELECT dst FROM edges WHERE src=? AND relation IN ({','.join('?' * len(relations))})",
                (current, *relations)).fetchall()
            if not rows or depth >= 3:
                found.append(current)
                continue
            for row in rows:
                if row["dst"] not in seen_ids:
                    seen_ids.add(row["dst"])
                    todo.append((row["dst"], depth + 1))
        return found

    # a function that names a table in its body uses it, even when it walks the
    # table by hand instead of calling through it (no link in the map for that)
    table_names: dict[str, list[dict]] = {}
    for record in records:
        if record.get("handlers"):
            table_names.setdefault(record["name"], []).append(record)

    def tables_named_in(node_id: int) -> list[int]:
        if not table_names or kind(node_id) in ("", "module", "file", "macro", "slot"):
            return []
        row = conn.execute("SELECT f.path FROM nodes n JOIN files f ON f.id=n.file_id WHERE n.id=?",
                           (node_id,)).fetchone()
        words: set[str] = set()
        for chunk in conn.execute("SELECT text FROM chunks WHERE node_id=? AND kind='code'", (node_id,)):
            words.update(_IDENT_RE.findall(chunk["text"]))
        hits = []
        for name in words & table_names.keys():
            same_file = [t for t in table_names[name] if row and t["path"] == row["path"]]
            # a same-named table in another file is a different table, unless
            # the name is the only one of its kind in the project
            chosen = same_file or (table_names[name] if len(table_names[name]) == 1 and len(name) > 3 else [])
            hits.extend(t["_nid"] for t in chosen)
        return hits

    offers: dict[int, tuple[int, str, int]] = {}

    def offer(node_id: int, link: tuple[int, str], via: int) -> None:
        if node_id not in by_id:
            return                               # already understood, or not a subject
        current = offers.get(node_id)
        if current is None or (link[0], -via) > (current[0], -current[2]):
            offers[node_id] = (link[0], link[1], via)

    for source in modeled:
        is_table = kind(source) not in _HOLDER_SKIP
        if not is_table:
            for table in tables_named_in(source):
                if table != source:
                    offer(table, _TABLE, source)
        rows = conn.execute(
            "SELECT relation, dst FROM edges WHERE src=? "
            "AND relation IN ('calls','calls_slot','registers')", (source,)).fetchall()
        for row in rows:
            if row["relation"] == "calls":
                for body in bodies(row["dst"]):
                    offer(body, _CALLED, source)
            elif row["relation"] == "registers":
                for body in bodies(row["dst"]):
                    # a table handed to a registration function is still a table
                    link = _TABLE if body in open_tables else _HANDLER if is_table else _CALLBACK
                    offer(body, link, source)
            else:
                # caller -> slot -> handlers. Ask about the table once before
                # its handlers one by one; a table already understood offers
                # its handlers itself.
                targets = conn.execute(
                    "SELECT dst FROM edges WHERE src=? AND relation='may_call'", (row["dst"],)).fetchall()
                dispatched = (_DISPATCHED if len(targets) <= MANY_TARGETS
                              else (5, f"one of {len(targets)} possible targets of"))
                for target in targets:
                    holders = [r["src"] for r in conn.execute(
                        "SELECT src FROM edges WHERE dst=? AND relation='registers'", (target["dst"],))]
                    pending = [h for h in holders if h in open_tables]
                    covered = any(h in modeled and kind(h) not in _HOLDER_SKIP for h in holders)
                    for table in pending:
                        offer(table, _TABLE, source)
                    if not pending and not covered:
                        for body in bodies(target["dst"]):
                            offer(body, dispatched, source)

    if not offers:
        return []
    recent = _last_subject_ids(store, Path(ledger_db))
    via_keys = {row["id"]: row["key"] for row in conn.execute(
        f"SELECT id, key FROM nodes WHERE id IN ({','.join('?' * len({o[2] for o in offers.values()}))})",
        tuple({o[2] for o in offers.values()}))}
    steps = []
    caller_counts: dict[int, int] = {}
    for node_id, (base, link, via) in offers.items():
        record = dict(by_id[node_id])
        # only code specific to this path counts: through shared helpers
        # everything leads everywhere
        leads = entry_reach(store, node_id, shared_above=SHARED_ABOVE, _callers=caller_counts)
        callers = record["callers"]
        specific = _specific_points(callers)
        path = _PATH_POINTS[record["category"]]
        continues = via in recent
        via_key = via_keys.get(via, "?")
        reasons = [f"{link} {via_key} +{base}"]
        if lead_points(leads):
            more = "+" if leads >= REACH_CAP else ""
            reasons.append(f"leads to {leads}{more} functions of its own +{lead_points(leads)}")
        if record.get("handlers"):
            reasons.append(f"{record['handlers']} handlers")
        elif callers <= 1:
            reasons.append(f"only reached from here +{specific}")
        elif specific:
            reasons.append(f"{callers} callers +{specific}")
        else:
            reasons.append(f"shared helper ({callers} callers) +0")
        if path:
            reasons.append(f"{record['category']} path +{path}")
        if continues:
            reasons.append("continues from your last answer +2")
        record.update({
            "step": "frontier", "via": via_key, "link": link,
            "priority": base + lead_points(leads) + specific + path + 2 * continues,
            "reasons": reasons,
        })
        steps.append(record)
    steps.sort(key=lambda item: (-item["priority"], item["key"]))
    return steps


__all__ = ["next_steps", "lead_points", "MIN_TABLE_HANDLERS"]
