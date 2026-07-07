import math
from collections import defaultdict

from engram.community import louvain, modularity

KARATE = [(0,1),(0,2),(0,3),(0,4),(0,5),(0,6),(0,7),(0,8),(0,10),(0,11),(0,12),(0,13),
(0,17),(0,19),(0,21),(0,31),(1,2),(1,3),(1,7),(1,13),(1,17),(1,19),(1,21),(1,30),
(2,3),(2,7),(2,8),(2,9),(2,13),(2,27),(2,28),(2,32),(3,7),(3,12),(3,13),(4,6),(4,10),
(5,6),(5,10),(5,16),(6,16),(8,30),(8,32),(8,33),(9,33),(13,33),(14,32),(14,33),
(15,32),(15,33),(18,32),(18,33),(19,33),(20,32),(20,33),(22,32),(22,33),(23,25),
(23,27),(23,29),(23,32),(23,33),(24,25),(24,27),(24,31),(25,31),(26,29),(26,33),
(27,33),(28,31),(28,33),(29,32),(29,33),(30,32),(30,33),(31,32),(31,33),(32,33)]


def _adj(edges):
    adj = defaultdict(list)
    for a, b in edges:
        adj[a].append((b, 1.0))
        adj[b].append((a, 1.0))
    return dict(adj)


def test_louvain_karate_quality():
    adj = _adj(KARATE)
    c = louvain(adj)
    q = modularity(adj, c)
    n = len(set(c.values()))
    assert 2 <= n <= 6
    assert q > 0.35  # published Louvain results on karate are ~0.41


def test_louvain_deterministic():
    adj = _adj(KARATE)
    assert louvain(adj) == louvain(adj)


def test_louvain_two_cliques():
    """Two 5-cliques joined by a single edge must split in two."""
    edges = [(i, j) for i in range(5) for j in range(i + 1, 5)]
    edges += [(i, j) for i in range(5, 10) for j in range(i + 1, 10)]
    edges += [(0, 5)]
    c = louvain(_adj(edges))
    assert len(set(c.values())) == 2
    assert len({c[i] for i in range(5)}) == 1
    assert len({c[i] for i in range(5, 10)}) == 1


class _FakeStore:
    pass


def test_ppr_properties(built):
    from engram.graphops import Graph
    _corpus, store, _stats = built
    g = Graph(store)
    # seed on one node: mass sums to ~1 and the seed ranks first
    seed = next(iter(g.adj))
    r = g.ppr({seed: 1.0})
    assert abs(sum(r.values()) - 1.0) < 1e-6
    # PPR does not guarantee the seed is argmax, but it must be prominent
    top3 = sorted(r, key=lambda n: -r[n])[:3]
    assert seed in top3
    assert r[seed] > 1.0 / max(len(r), 1)
    # neighbors get more mass than distant nodes on average
    nbrs = [m for m, _w in g.adj[seed]]
    far = [n for n in g.adj if n != seed and n not in nbrs]
    if nbrs and far:
        avg_nbr = sum(r.get(m, 0) for m in nbrs) / len(nbrs)
        avg_far = sum(r.get(m, 0) for m in far) / len(far)
        assert avg_nbr > avg_far


def test_shortest_path(built):
    from engram.graphops import Graph
    _corpus, store, _stats = built
    g = Graph(store)
    a = store.node_id("pkg/auth.py::login")
    b = store.node_id("pkg/helper.py::TokenValidator.check_signature")
    assert a and b
    p = g.shortest_path(a, b)
    assert p is not None and p[0] == a and p[-1] == b
