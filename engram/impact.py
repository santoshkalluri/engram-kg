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

_DEP_RELATIONS = ("calls", "imports", "inherits", "guarded_by", "decl_of",
                  # indirect: slot X --may_call--> f, caller --calls_slot--> slot X,
                  # ops table / caller --registers--> f
                  "may_call", "calls_slot", "registers", "expands")
# hops that are the same function / text, not a level of callers: a prototype
# (decl_of) and a macro (expands) do not use up --depth
_TRANSPARENT = ("decl_of", "expands", "may_call")
_LEVEL_SHOW = 40          # dependents printed per depth level (all are counted)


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


def _dependents(store: Store, ids: set[int]) -> list[tuple[int, int, str, str]]:
    """Edges INTO any of `ids`: (src_node, dst_node, relation, confidence)."""
    out = []
    ids = sorted(ids)
    rel_qm = ",".join("?" * len(_DEP_RELATIONS))
    for i in range(0, len(ids), 500):
        batch = ids[i:i + 500]
        qm = ",".join("?" * len(batch))
        for r in store.conn.execute(
                f"SELECT src, dst, relation, confidence FROM edges "
                f"WHERE dst IN ({qm}) AND relation IN ({rel_qm})",
                [*batch, *_DEP_RELATIONS]):
            out.append((r["src"], r["dst"], r["relation"], r["confidence"]))
    return out


def impact(store: Store, graph: Graph, name: str, depth: int = 3,
           _resolve=None) -> str:
    from .retrieve import Retriever
    retr = Retriever(store, graph)
    # exact key, exact name, qualified name, then fuzzy — impact must be
    # deterministic when the caller names the symbol precisely (names.py)
    from .names import describe
    res = retr._resolve(name)
    if res is None:
        return f"no node matching {name!r}"
    if res.how == "fuzzy":
        # a blast radius for the WRONG symbol is worse than none
        guess = store.get_nodes([res.nid])[res.nid]["key"]
        return (f"no symbol is named {name!r} exactly — impact not computed.\n"
                f"closest full-text match: {guess} (pass its exact name to analyse it)")
    nid = res.nid
    root = store.get_nodes([nid])[nid]
    from .freshness import describe as describe_map
    out = [f"IMPACT of {root['key']} "
           f"({root['kind']}, {root['file_path']}:{root['line_start']})",
           describe_map(store)]
    out.extend(describe(store, res, name))
    rmeta = json.loads(root["meta"]) if root["meta"] else {}
    if rmeta.get("config_stub"):
        out.append(f"  note: config stub, compiled only when {rmeta['config_stub']}; "
                   f"its callers prefer the real definition (links here are AMBIGUOUS)")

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

    # Breadth-first over edges INTO the frontier. Each dependent carries the
    # WEAKEST confidence on its best path from the target (an EXTRACTED call
    # into a node that was itself only AMBIGUOUSly linked is AMBIGUOUS).
    # Nodes reached only by `registers` (an ops table / setup code that stores
    # a pointer to it) are shown but not expanded: their callers do not call
    # the target (cold attack 2026-09-30, C3).
    conf_rank = {"OBSERVED": 0, "EXTRACTED": 1, "INFERRED": 2, "AMBIGUOUS": 3}
    worst = lambda a, b: a if conf_rank.get(a, 4) >= conf_rank.get(b, 4) else b
    seen: set[int] = {nid}
    path_conf: dict[int, str] = {nid: "EXTRACTED"}
    frontier: set[int] = {nid}
    # a prototype IS its definition(s): start from both, or the definition's
    # own callers (typically same-file) are lost
    impls = store.conn.execute(
        "SELECT e.dst, e.confidence, n.key FROM edges e JOIN nodes n ON n.id = e.dst "
        "WHERE e.src = ? AND e.relation = 'decl_of'", (nid,)).fetchall()
    if impls:
        out.append("  note: this is a prototype — its definition(s) are analysed too: "
                   + ", ".join(r["key"] for r in impls))
        for r in impls:
            seen.add(r["dst"])
            frontier.add(r["dst"])
            path_conf[r["dst"]] = r["confidence"]
    reg_only: set[int] = set()
    total, inferred_edges, entrypoints = 0, 0, []
    for level in range(1, depth + 1):
        # from a node reached only by `registers`, follow further registrations
        # (setup code registering the ops table) but never its callers
        hits = [h for h in _dependents(store, frontier) if h[0] not in seen
                and (h[1] not in reg_only or h[2] == "registers")]
        # prototypes / macros of something already reached are the same level:
        # pull their dependents in now instead of spending a depth step
        if not hits:
            break
        by_node: dict[int, tuple[str, str]] = {}
        nonreg: set[int] = set()              # reached by at least one real (non-registers) link

        def take(batch):
            for src, dst, rel, conf in batch:
                if rel != "registers":
                    nonreg.add(src)
                base = by_node[dst][1] if dst in by_node else path_conf.get(dst, "EXTRACTED")
                pc = worst(base, conf)
                cur = by_node.get(src)
                if (cur is None or conf_rank.get(pc, 4) < conf_rank.get(cur[1], 4)
                        or (pc == cur[1] and cur[0] == "registers" and rel != "registers")):
                    by_node[src] = (rel, pc)
        take(hits)
        for n in nonreg:                       # show the real link, not the registration
            if n in by_node and by_node[n][0] == "registers":
                # the real link's PATH confidence (its own edge chained with how
                # its target was reached) — never the bare edge's (cold attack 4)
                real = [(worst(path_conf.get(dst, "EXTRACTED"), conf), rel)
                        for src, dst, rel, conf in hits if src == n and rel != "registers"]
                if real:
                    pc, rel = min(real, key=lambda x: conf_rank.get(x[0], 4))
                    by_node[n] = (rel, pc)
        # prototypes / macros of something already reached are the same level:
        # pull their dependents in now instead of spending a depth step (their
        # confidence chains through the prototype's own)
        through = {h[0] for h in hits if h[2] in _TRANSPARENT}
        while through:
            more = [h for h in _dependents(store, through)
                    if h[0] not in seen and h[0] not in by_node]
            take(more)
            through = {h[0] for h in more if h[2] in _TRANSPARENT}
        for src, (_rel, pc) in by_node.items():
            path_conf[src] = pc
        inferred_edges += sum(1 for _r, c in by_node.values() if c in ("INFERRED", "AMBIGUOUS"))
        rows = store.get_nodes(list(by_node))
        out.append(f"\ndepth {level} — {len(by_node)} dependent(s):")
        ordered = sorted((n for n in by_node if n in rows),
                         key=lambda n: (conf_rank.get(by_node[n][1], 4), rows[n]["key"]))
        for shown, s in enumerate(ordered):
            if shown >= _LEVEL_SHOW:
                out.append(f"  ... +{len(ordered) - _LEVEL_SHOW} more at this depth")
                for rest in ordered[_LEVEL_SHOW:]:
                    meta_r = rows[rest]["meta"]
                    if meta_r and json.loads(meta_r).get("entrypoint"):
                        entrypoints.append(rows[rest]["key"])
                total += len(ordered) - _LEVEL_SHOW
                break
            rel, conf = by_node[s]
            r = rows[s]
            mark = "" if conf == "EXTRACTED" or conf == "OBSERVED" else f" [{conf}]"
            note = "  (registers it; its callers are not followed)" if rel == "registers" else ""
            ep = ""
            if r["meta"] and json.loads(r["meta"]).get("entrypoint"):
                ep = "  <- ENTRY POINT"
                entrypoints.append(r["key"])
            loc = f"  ({r['file_path']}:{r['line_start']})" if r["file_path"] else ""
            out.append(f"  {r['key']}  --{rel}-->{mark}{loc}{ep}{note}")
            total += 1
        seen |= set(by_node)
        frontier = set(by_node)
        # follow callers unless EVERY link to the node is a registration
        reg_only = {n for n in by_node if n not in nonreg}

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
    unknowns = _unknowns(store, root)
    if total == 0:
        out.append("no dependents found in the graph — this is NOT proof that "
                   "nothing uses it:")
    elif unknowns:
        out.append("may be incomplete — the graph cannot see:")
    out.extend(f"  - {why}" for why in unknowns)
    return "\n".join(out)


def _unknowns(store: Store, root) -> list[str]:
    """What the graph cannot see for this symbol — stated instead of 'safe'."""
    reasons: list[str] = []
    meta = json.loads(root["meta"]) if root["meta"] else {}
    path = root["file_path"] or ""
    if meta.get("entrypoint"):
        reasons.append(f"it is an entry point ({meta['entrypoint']}): callers "
                       f"live outside this repository")
    if path.endswith((".c", ".h", ".cc", ".cpp", ".cxx", ".hpp", ".hh")):
        if root["kind"] == "function" and not meta.get("static"):
            reasons.append("non-static C function: other translation units, "
                           "modules or assembly can call it by symbol")
        reasons.append("C calls through function pointers are linked only "
                       "where a registration (.field = fn, fn passed as an "
                       "argument) was extracted")
    elif path.endswith(".sol"):
        reasons.append("contracts are called by external transactions and other "
                       "contracts not in this repository")
    elif path.endswith((".py", ".pyi")):
        reasons.append("Python can call it dynamically (getattr, callbacks, "
                       "frameworks, entry_points) — run `engram observe` to "
                       "see real calls")
    same = store.conn.execute(
        "SELECT COUNT(*) FROM nodes WHERE name = ? AND id != ? AND kind = ?",
        (root["name"], root["id"], root["kind"])).fetchone()[0]
    if same:
        reasons.append(f"{same} other definition(s) share the name "
                       f"{root['name']!r}: call sites the linker could not "
                       f"attribute are not counted")
    fid = store.get_meta("fidelity")
    if fid and path:
        lang = next((l for l, f in json.loads(fid).items() if f == "regex"
                     and _lang_of(path) == l), None)
        if lang:
            reasons.append(f"{lang} is parsed with regex fidelity here — calls "
                           f"can be missed")
    if not meta.get("observed_calls"):
        reasons.append("no runtime evidence: it was never observed running")
    return reasons


def _lang_of(path: str) -> str | None:
    from .scan import LANG_BY_EXT
    import os
    return LANG_BY_EXT.get(os.path.splitext(path)[1].lower())
