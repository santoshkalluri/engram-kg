"""Blast-radius analysis: what depends on a symbol, directly and transitively.

The graph has held this answer all along (reverse call/import/inherit
closure, co-change coupling, trap scores, entry points) — this gives it a
verb. Direction matters: we walk edges INTO the target (dependents), the
opposite of what `explain` and `path` show.
"""

from __future__ import annotations

import json

from .graphops import Graph
from .store import Store

_DEP_RELATIONS = ("calls", "imports", "inherits", "guarded_by", "decl_of")


def _unguarded_reverse_closure(store: Store, nid: int,
                               max_depth: int = 12) -> set[int]:
    """Nodes from which failure propagates to `nid`: reverse BFS over call
    edges, never traversing an edge whose call site sits in a try: body.
    Dynamic-discovered edges default unguarded (optimistic: keeps recall)."""
    seen: set[int] = {nid}
    frontier: set[int] = {nid}
    for _ in range(max_depth):
        if not frontier:
            break
        qm = ",".join("?" * len(frontier))
        rows = store.conn.execute(
            f"SELECT src FROM edges WHERE dst IN ({qm}) "
            f"AND relation = 'calls' AND guarded = 0",
            sorted(frontier)).fetchall()
        new = {r["src"] for r in rows} - seen
        seen |= new
        frontier = new
    return seen


def _fails_via_own_path(store: Store, nid: int, test_id: int) -> bool | None:
    """Does failure propagate from `nid` to this test along edges the test
    ACTUALLY traversed (unguarded ones)? None = no trace data, caller falls
    back to the node-level closure."""
    if not store.conn.execute(
            "SELECT 1 FROM traced WHERE test = ? LIMIT 1",
            (test_id,)).fetchone():
        return None
    # chain gap: the test witnessed this function but never as a callee of
    # an in-root frame (stdlib dispatch in between) — own-path propagation
    # cannot see the route; fall back to the node-level closure
    if not store.conn.execute(
            "SELECT 1 FROM traced WHERE test = ? AND dst = ? LIMIT 1",
            (test_id, nid)).fetchone():
        return None
    # LEFT JOIN: bridged stdlib-gap edges have no static `calls` row — no
    # evidence of a guard means propagation continues (optimistic)
    rows = store.conn.execute(
        "SELECT t.src, t.dst FROM traced t "
        "LEFT JOIN edges e ON e.src = t.src AND e.dst = t.dst "
        "AND e.relation = 'calls' "
        "WHERE t.test = ? AND (e.guarded IS NULL OR e.guarded = 0)",
        (test_id,)).fetchall()
    radj: dict[int, set[int]] = {}
    for r in rows:
        radj.setdefault(r["dst"], set()).add(r["src"])
    seen = {nid}
    frontier = {nid}
    while frontier:
        new: set[int] = set()
        for x in frontier:
            new |= radj.get(x, set())
        new -= seen
        if test_id in new:
            return True
        seen |= new
        frontier = new
    return test_id in seen


def _dependents(store: Store, ids: set[int]) -> list[tuple[int, str, str]]:
    """Edges INTO any of `ids`: (src_node, relation, confidence)."""
    out = []
    qm = ",".join("?" * len(ids))
    rel_qm = ",".join("?" * len(_DEP_RELATIONS))
    for r in store.conn.execute(
            f"SELECT src, relation, confidence FROM edges "
            f"WHERE dst IN ({qm}) AND relation IN ({rel_qm})",
            [*ids, *_DEP_RELATIONS]):
        out.append((r["src"], r["relation"], r["confidence"]))
    return out


def impact(store: Store, graph: Graph, name: str, depth: int = 3,
           _resolve=None) -> str:
    from .retrieve import Retriever
    retr = Retriever(store, graph)
    # exact key, then unique exact name, then fuzzy — impact must be
    # deterministic when the caller names the symbol precisely
    nid = None
    row = store.conn.execute(
        "SELECT id FROM nodes WHERE key = ?", (name,)).fetchone()
    if row:
        nid = row["id"]
    else:
        rows = store.conn.execute(
            "SELECT id, kind FROM nodes WHERE name = ? "
            "ORDER BY CASE WHEN kind IN ('class','function','method',"
            "'constant','struct','contract','module') THEN 0 "
            "WHEN kind IN ('external','envvar') THEN 2 ELSE 1 END "
            "LIMIT 6", (name,)).fetchall()
        # code definitions > docs/sections > ext::/env:: boundary stubs
        code = [r for r in rows if r["kind"] in
                ("class", "function", "method", "constant", "struct",
                 "contract", "module")]
        real = [r for r in rows if r["kind"] not in ("external", "envvar")]
        if len(code) == 1:
            nid = code[0]["id"]
        elif len(code) > 1:
            # same-named code nodes (vendored/example copies): the real
            # definition is the most-connected one
            nid = max((c["id"] for c in code), key=lambda i: store.conn.execute(
                "SELECT COUNT(*) FROM edges WHERE src=? OR dst=?",
                (i, i)).fetchone()[0])
        elif not code and len(real) == 1:
            nid = real[0]["id"]
        elif not real and len(rows) == 1:
            nid = rows[0]["id"]
    if nid is None:
        nid = retr._best_node(name)
    if nid is None:
        return f"no node matching {name!r}"
    root = store.get_nodes([nid])[nid]
    out = [f"IMPACT of {root['key']} "
           f"({root['kind']}, {root['file_path']}:{root['line_start']})"]

    # witnessed tier: tests OBSERVED reaching this function during a traced
    # run (attribution is transitive). Split by failure propagation: a
    # test only fails if some reverse call path avoids try:-guarded sites.
    wit = store.conn.execute(
        "SELECT n.id AS tid, n.key, e.weight FROM edges e "
        "JOIN nodes n ON e.src = n.id "
        "WHERE e.dst = ? AND e.relation = 'exercises' "
        "ORDER BY e.weight DESC", (nid,)).fetchall()
    if wit:
        unguarded = _unguarded_reverse_closure(store, nid)
        will_fail, shielded = [], []
        for w in wit:
            v = _fails_via_own_path(store, nid, w["tid"])
            if v is None:                    # no per-test trace: node-level
                v = w["tid"] in unguarded
            (will_fail if v else shielded).append(w)
        if will_fail:
            out.append(f"\nwitnessed by {len(will_fail)} test(s) with an "
                       f"unguarded call path — these fail if it breaks:")
            out.extend(f"  {w['key']}  ({int(w['weight'])} calls observed)"
                       for w in will_fail)
        if shielded:
            out.append(f"\nwitnessed but shielded ({len(shielded)} test(s) — "
                       f"every known path crosses a try: guard. CAUTION: "
                       f"shielded is NOT safe — a swallowed failure leaves "
                       f"degraded data/state behind, and these tests usually "
                       f"still break downstream. For total blast radius, "
                       f"count them in):")
            out.extend(f"  {w['key']}" for w in shielded)

    seen: set[int] = {nid}
    frontier: set[int] = {nid}
    total, inferred_edges, entrypoints = 0, 0, []
    for level in range(1, depth + 1):
        hits = [(s, rel, conf) for s, rel, conf in _dependents(store, frontier)
                if s not in seen]
        if not hits:
            break
        by_node: dict[int, tuple[str, str]] = {}
        for s, rel, conf in hits:
            by_node.setdefault(s, (rel, conf))
            if conf in ("INFERRED", "AMBIGUOUS"):
                inferred_edges += 1
        rows = store.get_nodes(list(by_node))
        out.append(f"\ndepth {level} — {len(by_node)} dependent(s):")
        for s in sorted(by_node, key=lambda n: rows[n]["key"] if n in rows else ""):
            if s not in rows:
                continue
            rel, conf = by_node[s]
            r = rows[s]
            mark = "" if conf == "EXTRACTED" or conf == "OBSERVED" else f" [{conf}]"
            ep = ""
            if r["meta"] and json.loads(r["meta"]).get("entrypoint"):
                ep = "  <- ENTRY POINT"
                entrypoints.append(r["key"])
            out.append(f"  {r['key']}  --{rel}-->{mark}"
                       f"  ({r['file_path']}:{r['line_start']}){ep}")
            total += 1
        seen |= set(by_node)
        frontier = set(by_node)

    # hidden coupling: co-change partners of the target's file
    if root["file_path"]:
        partners = retr._co_change_partners(root["file_path"])
        if partners:
            out.append("\nhidden coupling (files that change together, "
                       "no structural edge):")
            out.extend(f"  {p}" for p in partners[:5])

    g = retr._file_git_meta(root["file_path"]) if root["file_path"] else None
    if g and g.get("trap_score") and g["trap_score"] >= 0.35:
        out.append(f"\nCAUTION: {root['file_path']} trap score "
                   f"{g['trap_score']} ({g.get('fix_commits', 0)} fixes / "
                   f"{g.get('commits', 0)} commits) — changes here bite")

    out.append(f"\nblast radius: {total} dependents within depth {depth}"
               + (f"; reaches {len(entrypoints)} entry point(s)"
                  if entrypoints else "")
               + (f"; {inferred_edges} edge(s) inferred, not extracted —"
                  f" verify those" if inferred_edges else ""))
    if total == 0:
        out.append("nothing in the graph depends on this symbol — "
                   "safe to change as far as static + runtime evidence goes")
    return "\n".join(out)
