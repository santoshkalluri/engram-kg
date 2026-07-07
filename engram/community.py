"""Community detection: pure-Python Louvain (deterministic, seeded ordering)
plus label generation from member-name TF-IDF. No dependencies.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict

from .graphops import Graph
from .ids import subtokens
from .store import Store

_STOP = {
    "the", "and", "for", "with", "from", "this", "that", "get", "set",
    "test", "tests", "src", "lib", "main", "init", "index", "util", "utils",
    "py", "js", "ts", "md", "file", "type", "types", "def", "self",
}


def louvain(adj: dict[int, list[tuple[int, float]]],
            resolution: float = 1.0, max_passes: int = 10) -> dict[int, int]:
    """Louvain modularity optimization. Deterministic: nodes visited in
    sorted order, ties broken by lowest community id."""
    nodes = sorted(adj)
    if not nodes:
        return {}

    # current graph (collapses between passes)
    cur_adj: dict[int, dict[int, float]] = {
        n: defaultdict(float) for n in nodes}
    for n, nbrs in adj.items():
        for m, w in nbrs:
            if n != m:
                cur_adj[n][m] += w
    membership = {n: n for n in nodes}          # original node -> community
    node_group: dict[int, list[int]] = {n: [n] for n in nodes}

    for _pass in range(max_passes):
        cur_nodes = sorted(cur_adj)
        m2 = sum(sum(ws.values()) for ws in cur_adj.values())  # 2m
        if m2 == 0:
            break
        deg = {n: sum(cur_adj[n].values()) for n in cur_nodes}
        comm = {n: n for n in cur_nodes}
        comm_deg = dict(deg)
        improved_any = False

        for _iter in range(20):
            moved = False
            for n in cur_nodes:
                cn = comm[n]
                # weights from n to each neighboring community (self-loop stays
                # with n wherever it moves, so it never counts as a link)
                links: dict[int, float] = defaultdict(float)
                for m, w in cur_adj[n].items():
                    if m != n:
                        links[comm[m]] += w
                comm_deg[cn] -= deg[n]
                best_c, best_gain = cn, 0.0
                for c, w_in in sorted(links.items()):
                    gain = w_in - resolution * comm_deg[c] * deg[n] / m2
                    base = links.get(cn, 0.0) - resolution * comm_deg[cn] * deg[n] / m2
                    if gain - base > best_gain + 1.0e-12:
                        best_gain = gain - base
                        best_c = c
                comm_deg[best_c] += deg[n]
                if best_c != cn:
                    comm[n] = best_c
                    moved = True
                    improved_any = True
            if not moved:
                break

        if not improved_any:
            break
        # collapse communities into super-nodes
        groups: dict[int, list[int]] = defaultdict(list)
        for n in cur_nodes:
            groups[comm[n]].append(n)
        # collapse; intra-community mass becomes a self-loop so later passes
        # still see internal density (dropping it over-merges everything)
        new_adj: dict[int, dict[int, float]] = {c: defaultdict(float) for c in groups}
        for n in cur_nodes:
            cn = comm[n]
            for m, w in cur_adj[n].items():
                new_adj[cn][comm[m]] += w
        new_group: dict[int, list[int]] = {}
        for c, members in groups.items():
            orig: list[int] = []
            for sm in members:
                orig.extend(node_group[sm])
            new_group[c] = orig
        for c, orig in new_group.items():
            for n in orig:
                membership[n] = c
        node_group = new_group
        cur_adj = new_adj
        if len(groups) == len(cur_nodes):
            break

    # renumber by size desc, stable tiebreak on sorted member ids
    by_comm: dict[int, list[int]] = defaultdict(list)
    for n, c in membership.items():
        by_comm[c].append(n)
    order = sorted(by_comm.items(), key=lambda kv: (-len(kv[1]), sorted(kv[1])))
    remap = {old: i for i, (old, _members) in enumerate(order)}
    return {n: remap[c] for n, c in membership.items()}


def modularity(adj: dict[int, list[tuple[int, float]]],
               assignment: dict[int, int]) -> float:
    m2 = sum(w for nbrs in adj.values() for _m, w in nbrs)
    if m2 == 0:
        return 0.0
    deg = {n: sum(w for _m, w in nbrs) for n, nbrs in adj.items()}
    q = 0.0
    comm_deg: dict[int, float] = defaultdict(float)
    for n, c in assignment.items():
        comm_deg[c] += deg.get(n, 0.0)
    intra: dict[int, float] = defaultdict(float)
    for n, nbrs in adj.items():
        for m, w in nbrs:
            if assignment.get(n) == assignment.get(m):
                intra[assignment[n]] += w
    for c, dsum in comm_deg.items():
        q += intra.get(c, 0.0) / m2 - (dsum / m2) ** 2
    return q


def label_communities(store: Store, assignment: dict[int, int]) -> dict[int, str]:
    """TF-IDF over member subtokens -> 2-4 word labels. Deterministic."""
    members: dict[int, list[int]] = defaultdict(list)
    for nid, c in assignment.items():
        members[c].append(nid)
    docs: dict[int, Counter] = {}
    df: Counter = Counter()
    all_nodes = store.get_nodes([n for ms in members.values() for n in ms])
    for c, ms in members.items():
        cnt: Counter = Counter()
        for nid in ms:
            row = all_nodes.get(nid)
            if row is None:
                continue
            for t in subtokens(row["name"]):
                if t not in _STOP and len(t) >= 3:
                    cnt[t] += 1
            fp = row["file_path"] or ""
            for seg in fp.split("/")[:-1]:
                for t in subtokens(seg):
                    if t not in _STOP and len(t) >= 3:
                        cnt[t] += 0.5 if isinstance(cnt[t], float) else 1
        docs[c] = cnt
        for t in cnt:
            df[t] += 1
    n_comm = max(len(docs), 1)
    labels: dict[int, str] = {}
    for c, cnt in docs.items():
        scored = sorted(
            ((tf * math.log(1 + n_comm / df[t]), t) for t, tf in cnt.items()),
            key=lambda x: (-x[0], x[1]))
        words = [t for _s, t in scored[:3]]
        labels[c] = " ".join(w.capitalize() for w in words) if words else f"Community {c}"
    return labels


def cohesion_scores(adj: dict[int, list[tuple[int, float]]],
                    assignment: dict[int, int]) -> dict[int, float]:
    """Intra-community edge fraction per community (0..1)."""
    intra: Counter = Counter()
    total: Counter = Counter()
    for n, nbrs in adj.items():
        cn = assignment.get(n)
        for m, _w in nbrs:
            total[cn] += 1
            if assignment.get(m) == cn:
                intra[cn] += 1
    return {c: (intra[c] / total[c] if total[c] else 0.0) for c in total}


def stabilize_communities(store: Store, assignment: dict[int, int],
                          labels: dict[int, str]) -> tuple[dict[int, int], dict[int, str]]:
    """Reuse previous community ids/labels by maximum member overlap.

    Louvain's provisional ids are deterministic for one graph, but they can
    renumber after a rebuild when community sizes shift. Previous node
    assignments in the store are the durable identity anchor.
    """
    if not assignment:
        return {}, {}

    previous: dict[int, int] = {}
    for r in store.conn.execute(
            "SELECT id, community FROM nodes WHERE community IS NOT NULL"):
        if r["id"] in assignment and r["community"] is not None:
            previous[r["id"]] = r["community"]
    if not previous:
        return dict(assignment), dict(labels)

    old_labels = {
        r["id"]: r["label"] for r in store.conn.execute(
            "SELECT id, label FROM communities")
    }
    new_members: dict[int, set[int]] = defaultdict(set)
    old_members: dict[int, set[int]] = defaultdict(set)
    for nid, c in assignment.items():
        new_members[c].add(nid)
    for nid, c in previous.items():
        old_members[c].add(nid)

    candidates: list[tuple[float, int, int, int, int]] = []
    for new_c, members in new_members.items():
        for old_c, old in old_members.items():
            overlap = len(members & old)
            if not overlap:
                continue
            union = len(members | old)
            jaccard = overlap / union if union else 0.0
            candidates.append((-jaccard, -overlap, -len(old), old_c, new_c))

    remap: dict[int, int] = {}
    used_old: set[int] = set()
    for _score, _overlap, _old_size, old_c, new_c in sorted(candidates):
        if new_c in remap or old_c in used_old:
            continue
        remap[new_c] = old_c
        used_old.add(old_c)

    used_ids = set(old_members) | set(remap.values())
    next_id = 0
    if used_ids:
        next_id = max(used_ids) + 1
    for new_c, members in sorted(new_members.items(),
                                 key=lambda kv: (-len(kv[1]), sorted(kv[1]))):
        if new_c in remap:
            continue
        while next_id in used_ids:
            next_id += 1
        remap[new_c] = next_id
        used_ids.add(next_id)

    stable = {nid: remap[c] for nid, c in assignment.items()}
    stable_labels: dict[int, str] = {}
    for new_c, stable_c in remap.items():
        stable_labels[stable_c] = old_labels.get(stable_c) or labels.get(new_c, f"Community {stable_c}")
    return stable, stable_labels


def detect_and_store(store: Store, graph: Graph) -> dict[int, int]:
    assignment = louvain(graph.adj)
    if not assignment:
        return {}
    provisional_labels = label_communities(store, assignment)
    assignment, labels = stabilize_communities(store, assignment, provisional_labels)
    coh = cohesion_scores(graph.adj, assignment)
    sizes: Counter = Counter(assignment.values())
    info = []
    for c in sorted(sizes):
        members = [n for n, cc in assignment.items() if cc == c]
        top = sorted(members, key=lambda n: -len(graph.adj.get(n, [])))[:5]
        rows = store.get_nodes(top)
        summary = ", ".join(rows[n]["name"] for n in top if n in rows)
        info.append((c, labels.get(c, f"Community {c}"), sizes[c],
                     round(coh.get(c, 0.0), 4), summary))
    store.set_communities(assignment, info)
    return assignment
