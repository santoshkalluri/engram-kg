"""Global PageRank must rank, not flatten, on big maps.

Seeding every node and running the local-push approximation collapses once a
map has enough nodes: each node's 1/N share sits below the push threshold
(epsilon * weighted degree), no push happens, and every node scores 1/N. The
kernel map (5.2M nodes) showed exactly that: CENTRAL listed the first fifty
node ids at pr=0.0000. The global ranking goes through power iteration.
"""
from collections import defaultdict

from engram.graphops import Graph


def _big_graph(n: int = 200_000, hub_leaves: int = 50, w: float = 10.0) -> Graph:
    g = Graph.__new__(Graph)
    g.n_nodes = n
    g.lazy = False
    g.relations = defaultdict(list)
    adj: dict[int, list[tuple[int, float]]] = defaultdict(list)
    for leaf in range(1, hub_leaves + 1):          # one hub, node 0
        adj[0].append((leaf, w))
        adj[leaf].append((0, w))
    for a in range(hub_leaves + 1, n - 1, 2):        # the rest: disjoint pairs
        adj[a].append((a + 1, w))
        adj[a + 1].append((a, w))
    g.adj = adj
    g.wdeg = {k: sum(x for _, x in v) for k, v in adj.items()}
    return g


def test_global_pagerank_ranks_the_hub_on_a_big_graph():
    g = _big_graph()
    pr = g.global_pagerank(max_iter=4)
    assert pr, "empty ranking"
    assert len(set(round(v, 12) for v in pr.values())) > 1, "uniform scores: nothing was ranked"
    top = sorted(pr.items(), key=lambda kv: -kv[1])[:5]
    assert top[0][0] == 0, f"hub should rank first, got {top}"
    assert top[0][1] > 5 * top[1][1], f"hub should stand clear of the rest: {top}"


def test_push_approximation_is_not_used_for_the_global_ranking(monkeypatch):
    g = _big_graph(n=2_000, hub_leaves=5)

    def boom(*a, **k):
        raise AssertionError("global ranking went through the local-push approximation")

    monkeypatch.setattr(g, "ppr_push", boom)
    pr = g.global_pagerank(max_iter=3)
    assert max(pr, key=pr.get) == 0
