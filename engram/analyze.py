"""Graph analysis: central nodes (PageRank, not raw degree), bridges between
communities, and suggested questions the graph can answer well."""

from __future__ import annotations

from collections import defaultdict

from .graphops import Graph
from .store import Store


def central_nodes(store: Store, graph: Graph, k: int = 12) -> list[dict]:
    pr = graph.global_pagerank()
    top = sorted(pr.items(), key=lambda kv: -kv[1])[:k]
    rows = store.get_nodes([n for n, _ in top])
    out = []
    for nid, score in top:
        r = rows.get(nid)
        if r:
            out.append({"key": r["key"], "kind": r["kind"], "pagerank": round(score, 5),
                        "degree": graph.degree(nid)})
    return out


def bridges(store: Store, graph: Graph, k: int = 10) -> list[dict]:
    """Cross-community edges with the strongest weights — the surprising
    connections that stitch subsystems together."""
    comm: dict[int, int] = {}
    for r in store.conn.execute("SELECT id, community FROM nodes WHERE community IS NOT NULL"):
        comm[r["id"]] = r["community"]
    labels: dict[int, str] = {r["id"]: r["label"] for r in
                              store.conn.execute("SELECT id, label FROM communities")}
    seen: set[tuple[int, int]] = set()
    cand: list[tuple[float, int, int]] = []
    for n, nbrs in graph.adj.items():
        for m, w in nbrs:
            a, b = (n, m) if n < m else (m, n)
            if (a, b) in seen:
                continue
            seen.add((a, b))
            ca, cb = comm.get(a), comm.get(b)
            if ca is not None and cb is not None and ca != cb:
                cand.append((w, a, b))
    cand.sort(key=lambda t: -t[0])
    rows = store.get_nodes([x for _w, a, b in cand[:k] for x in (a, b)])
    out = []
    for w, a, b in cand[:k]:
        ra, rb = rows.get(a), rows.get(b)
        if not ra or not rb:
            continue
        info = graph.oriented(a, b)
        rel = info[0][2] if info else "?"
        conf = info[0][3] if info else "?"
        out.append({
            "src": ra["key"], "dst": rb["key"], "relation": rel, "confidence": conf,
            "src_community": labels.get(comm[a], str(comm[a])),
            "dst_community": labels.get(comm[b], str(comm[b])),
        })
    return out


def suggested_questions(store: Store, graph: Graph, k: int = 5) -> list[str]:
    qs: list[str] = []
    for b in bridges(store, graph, k=3):
        qs.append(f"How does {b['src_community']} connect to {b['dst_community']} "
                  f"(via {b['src'].split('::')[-1].split('/')[-1]})?")
    for c in central_nodes(store, graph, k=3):
        name = c["key"].split("::")[-1].split("/")[-1]
        qs.append(f"What depends on {name} and what would break if it changed?")
    hubs: dict[int, int] = defaultdict(int)
    for r in store.conn.execute(
            "SELECT src FROM edges WHERE relation='calls'"):
        hubs[r["src"]] += 1
    if hubs:
        top_caller = max(hubs, key=lambda n: hubs[n])
        row = store.get_nodes([top_caller]).get(top_caller)
        if row:
            qs.append(f"Trace the flow through {row['name']} — what does it orchestrate?")
    return qs[:k]
