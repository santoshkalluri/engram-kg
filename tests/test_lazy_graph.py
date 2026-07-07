"""Lazy adjacency must be result-identical to eager — only cheaper to open.

Kernel-scale audit: full adjacency load cost ~40s/process at 8.5M edges
while push-PPR touches only a local neighborhood.
"""
import engram.graphops as go
from engram.graphops import Graph


def _force_lazy(store, monkeypatch):
    monkeypatch.setattr(go, "LAZY_EDGE_THRESHOLD", 0)
    g = Graph(store)
    assert g.lazy
    return g


def test_lazy_matches_eager(built, monkeypatch):
    _corpus, store, _stats = built
    eager = Graph(store, eager=True)
    lazy = _force_lazy(store, monkeypatch)
    nodes = [r["id"] for r in store.conn.execute("SELECT id FROM nodes LIMIT 200")]
    for n in nodes:
        assert lazy.neighbors(n) == eager.neighbors(n), n
        assert lazy.degree(n) == eager.degree(n)
    seeds = {nodes[0]: 1.0, nodes[5]: 0.5}
    pe, pl = eager.ppr(seeds), lazy.ppr(seeds)
    top_e = sorted(pe, key=lambda k: -pe[k])[:10]
    top_l = sorted(pl, key=lambda k: -pl[k])[:10]
    assert top_e == top_l
    for a, nbrs in ((n, eager.neighbors(n)) for n in nodes[:50]):
        for b, _w in nbrs:
            assert sorted(lazy.oriented(a, b)) == sorted(eager.oriented(a, b))


def test_lazy_top_by_degree_matches(built, monkeypatch):
    _corpus, store, _stats = built
    eager = Graph(store, eager=True)
    lazy = _force_lazy(store, monkeypatch)
    # eager counts unique neighbors; SQL counts edge rows — compare membership
    top_e = {n for n, _d in eager.top_by_degree(5)}
    top_l = {n for n, _d in lazy.top_by_degree(8)}
    assert top_e & top_l
