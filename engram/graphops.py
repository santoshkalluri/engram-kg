"""In-memory graph operations over the store: personalized PageRank,
shortest paths, degrees, node specificity. Pure stdlib.

Edge weight = base relation weight x confidence score. PPR runs on the
undirected view (information flows both ways for retrieval) with degree
normalization, damping 0.85, and convergence-checked power iteration.
"""

from __future__ import annotations

import heapq
import math
from collections import defaultdict

from .store import Store

RELATION_WEIGHTS = {
    "calls": 1.0,
    "inherits": 1.0,
    "contains": 0.85,
    "imports": 0.6,
    "references": 0.8,
    "links": 0.7,
    "similar": 0.55,
    "defines": 0.9,
    "co_changes": 0.5,
    "reads_env": 0.6,
}


class Graph:
    """Weighted undirected adjacency built once per process from the store."""

    def __init__(self, store: Store):
        self.adj: dict[int, list[tuple[int, float]]] = defaultdict(list)
        self.relations: dict[tuple[int, int], list[tuple[str, str, float]]] = defaultdict(list)
        w_acc: dict[tuple[int, int], float] = defaultdict(float)
        for r in store.all_edges():
            w = RELATION_WEIGHTS.get(r["relation"], 0.5) * max(0.05, min(r["score"], 1.0))
            a, b = r["src"], r["dst"]
            key = (a, b) if a < b else (b, a)
            w_acc[key] = max(w_acc[key], w)
            self.relations[(a, b)].append((r["relation"], r["confidence"], r["score"]))
        for (a, b), w in w_acc.items():
            self.adj[a].append((b, w))
            self.adj[b].append((a, w))
        self.wdeg: dict[int, float] = {
            n: sum(w for _m, w in nbrs) for n, nbrs in self.adj.items()}
        self.n_nodes = store.node_count()

    def degree(self, node: int) -> int:
        return len(self.adj.get(node, ()))

    def specificity(self, node: int) -> float:
        """Graph-native IDF: rare nodes carry more seed mass (HippoRAG)."""
        return 1.0 / (1.0 + math.log1p(len(self.adj.get(node, ()))))

    def ppr(self, seeds: dict[int, float], damping: float = 0.85,
            max_iter: int = 40, tol: float = 1.0e-8) -> dict[int, float]:
        """Personalized PageRank via power iteration. seeds: node -> mass."""
        total = sum(seeds.values())
        if total <= 0:
            return {}
        restart = {n: v / total for n, v in seeds.items() if v > 0}
        rank = dict(restart)
        for _ in range(max_iter):
            nxt: dict[int, float] = defaultdict(float)
            dangling = 0.0
            for n, rv in rank.items():
                nbrs = self.adj.get(n)
                if not nbrs:
                    dangling += rv
                    continue
                wd = self.wdeg[n]
                for m, w in nbrs:
                    nxt[m] += damping * rv * (w / wd)
            leaked = 1.0 - damping + damping * dangling
            for n, rv in restart.items():
                nxt[n] += leaked * rv
            delta = 0.0
            keys = set(nxt) | set(rank)
            for k in keys:
                delta += abs(nxt.get(k, 0.0) - rank.get(k, 0.0))
            rank = dict(nxt)
            if delta < tol:
                break
        return rank

    def shortest_path(self, src: int, dst: int) -> list[int] | None:
        """Dijkstra on 1/weight lengths — strong edges are short."""
        if src == dst:
            return [src]
        dist = {src: 0.0}
        prev: dict[int, int] = {}
        pq: list[tuple[float, int]] = [(0.0, src)]
        while pq:
            d, n = heapq.heappop(pq)
            if n == dst:
                path = [dst]
                while path[-1] != src:
                    path.append(prev[path[-1]])
                return list(reversed(path))
            if d > dist.get(n, math.inf):
                continue
            for m, w in self.adj.get(n, ()):
                nd = d + 1.0 / max(w, 0.05)
                if nd < dist.get(m, math.inf):
                    dist[m] = nd
                    prev[m] = n
                    heapq.heappush(pq, (nd, m))
        return None

    def neighbors(self, node: int) -> list[tuple[int, float]]:
        return self.adj.get(node, [])

    def edge_info(self, a: int, b: int) -> list[tuple[str, str, float]]:
        return self.relations.get((a, b), []) or self.relations.get((b, a), [])

    def oriented(self, a: int, b: int) -> list[tuple[int, int, str, str, float]]:
        """Edge facts with true stored direction: (src, dst, rel, conf, score)."""
        out = [(a, b, rel, conf, sc) for rel, conf, sc in self.relations.get((a, b), [])]
        out += [(b, a, rel, conf, sc) for rel, conf, sc in self.relations.get((b, a), [])]
        return out

    def top_by_degree(self, k: int = 10) -> list[tuple[int, int]]:
        return sorted(((n, len(nb)) for n, nb in self.adj.items()),
                      key=lambda t: -t[1])[:k]

    def global_pagerank(self, damping: float = 0.85, max_iter: int = 40) -> dict[int, float]:
        nodes = list(self.adj)
        if not nodes:
            return {}
        seeds = {n: 1.0 for n in nodes}
        return self.ppr(seeds, damping, max_iter)
