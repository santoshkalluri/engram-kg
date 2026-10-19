"""In-memory graph operations over the store: personalized PageRank,
shortest paths, degrees, node specificity. Pure stdlib.

Edge weight = base relation weight x confidence score. PPR runs on the
undirected view (information flows both ways for retrieval) with degree
normalization, damping 0.85, and convergence-checked power iteration.
"""

from __future__ import annotations

import json
import heapq
import math
import struct
import time
from array import array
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

_CACHE_KEY = "weighted-undirected-v1"
_CACHE_MAGIC = b"EGA1"
# Above this edge count, loading the whole adjacency per process costs tens
# of seconds (measured: ~40s at 8.5M edges on a kernel tree) while push-PPR
# only ever touches a local neighborhood — fetch neighborhoods on demand.
LAZY_EDGE_THRESHOLD = 1_500_000


class Graph:
    """Weighted undirected adjacency built once per process from the store.

    Lazy mode (edge_count > LAZY_EDGE_THRESHOLD): nothing is preloaded;
    neighborhoods are fetched from SQL as traversals touch them.
    """

    def __init__(self, store: Store, eager: bool = False, use_cache: bool = True):
        """Never writes to the store: the adjacency cache is written at build
        time (save_cache), so a query-time load is a pure read. use_cache=False:
        the build's own load, which must see the edges it just linked."""
        started = time.perf_counter()
        self.n_nodes = store.node_count()
        self.adj: dict[int, list[tuple[int, float]]] = defaultdict(list)
        self.relations: dict[tuple[int, int], list[tuple[str, str, float]]] = defaultdict(list)
        # build-time consumers (Louvain, global pagerank) need the full
        # graph and have already paid the build cost — they pass eager=True
        self.lazy = not eager and store.edge_count() > LAZY_EDGE_THRESHOLD
        if self.lazy:
            self._store = store
            self._fetched: set[int] = set()
            self.wdeg: dict[int, float] = {}
            self._record_load_meta(store, started, cache_hit=False)
            return
        stamp = self._cache_stamp(store)
        payload = store.graph_cache_payload(_CACHE_KEY, stamp) if use_cache else None
        if payload and self._load_cache(payload):
            self._record_load_meta(store, started, cache_hit=True)
            return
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
        self._finish_adjacency()
        self._record_load_meta(store, started, cache_hit=False)

    def save_cache(self, store: Store) -> bool:
        """Store this adjacency as the cache for the store's CURRENT stamp
        (call after the build stamp is final). Maps big enough to load lazily
        never read the cache, so none is written for them."""
        if self.lazy or store.edge_count() > LAZY_EDGE_THRESHOLD:
            return False
        w_acc = {(a, b): w for a, nbrs in self.adj.items() for b, w in nbrs if a <= b}
        store.set_graph_cache_payload(_CACHE_KEY, self._cache_stamp(store),
                                      self._dump_cache(w_acc))
        return True

    def _cache_stamp(self, store: Store) -> str:
        return Graph.cache_stamp(store)

    @staticmethod
    def cache_stamp(store: Store) -> str:
        return "|".join([
            store.get_meta("last_build", "") or "",
            str(store.node_count()),
            str(store.edge_count()),
        ])

    def _finish_adjacency(self) -> None:
        for nbrs in self.adj.values():
            nbrs.sort(key=lambda t: t[0])
        self.wdeg = {n: sum(w for _m, w in nbrs) for n, nbrs in self.adj.items()}

    def _record_load_meta(self, store: Store, started: float, cache_hit: bool) -> None:
        setter = getattr(store, "set_meta", None)
        if setter is None:
            return
        try:
            setter("graph_load_ms", f"{(time.perf_counter() - started) * 1000.0:.3f}")
            setter("graph_cache_hit", "1" if cache_hit else "0")
        except Exception:
            pass

    def _dump_cache(self, w_acc: dict[tuple[int, int], float]) -> bytes:
        pairs = array("Q")
        weights = array("d")
        for (a, b), w in sorted(w_acc.items()):
            pairs.extend((a, b))
            weights.append(w)
        rels = [
            [a, b, rel, conf, sc]
            for (a, b), facts in sorted(self.relations.items())
            for rel, conf, sc in facts
        ]
        header = json.dumps({
            "n_nodes": self.n_nodes,
            "edges": len(weights),
            "pairs_bytes": len(pairs) * pairs.itemsize,
            "weights_bytes": len(weights) * weights.itemsize,
            "relations": rels,
        }, separators=(",", ":")).encode("utf-8")
        return (
            _CACHE_MAGIC
            + struct.pack(">I", len(header))
            + header
            + pairs.tobytes()
            + weights.tobytes()
        )

    def _load_cache(self, payload: bytes) -> bool:
        try:
            if not payload.startswith(_CACHE_MAGIC):
                return False
            header_len = struct.unpack(">I", payload[len(_CACHE_MAGIC):len(_CACHE_MAGIC) + 4])[0]
            pos = len(_CACHE_MAGIC) + 4
            header = json.loads(payload[pos:pos + header_len].decode("utf-8"))
            pos += header_len
            pairs_bytes = int(header["pairs_bytes"])
            weights_bytes = int(header["weights_bytes"])
            pairs = array("Q")
            pairs.frombytes(payload[pos:pos + pairs_bytes])
            pos += pairs_bytes
            weights = array("d")
            weights.frombytes(payload[pos:pos + weights_bytes])
            if len(pairs) != len(weights) * 2:
                return False
            self.n_nodes = int(header.get("n_nodes", self.n_nodes))
            self.adj.clear()
            self.relations.clear()
            for i, w in enumerate(weights):
                a = int(pairs[i * 2])
                b = int(pairs[i * 2 + 1])
                self.adj[a].append((b, float(w)))
                self.adj[b].append((a, float(w)))
            for a, b, rel, conf, sc in header.get("relations", []):
                self.relations[(int(a), int(b))].append((str(rel), str(conf), float(sc)))
            self._finish_adjacency()
            return True
        except (KeyError, TypeError, ValueError, struct.error, json.JSONDecodeError):
            self.adj.clear()
            self.relations.clear()
            return False

    def _ensure(self, node: int) -> None:
        """Lazy mode: fetch one node's neighborhood (and its relation facts)."""
        if not self.lazy or node in self._fetched:
            return
        self._fetched.add(node)
        rows = self._store.conn.execute(
            "SELECT src, dst, relation, confidence, score FROM edges "
            "WHERE src = ? "
            "UNION ALL "
            "SELECT src, dst, relation, confidence, score FROM edges "
            "WHERE dst = ?", (node, node)).fetchall()
        w_acc: dict[int, float] = {}
        for r in rows:
            a, b = r["src"], r["dst"]
            if a == b:
                continue
            m = b if a == node else a
            # relations keyed by stored direction; only the endpoint fetched
            # first records them (both-fetched pairs stay deduped)
            if m not in self._fetched:
                self.relations[(a, b)].append(
                    (r["relation"], r["confidence"], r["score"]))
            w = RELATION_WEIGHTS.get(r["relation"], 0.5) * \
                max(0.05, min(r["score"], 1.0))
            w_acc[m] = max(w_acc.get(m, 0.0), w)
        nbrs = sorted(w_acc.items())
        self.adj[node] = nbrs
        self.wdeg[node] = sum(w for _m, w in nbrs)

    def degree(self, node: int) -> int:
        return len(self.neighbors(node))

    def specificity(self, node: int) -> float:
        """Graph-native IDF: rare nodes carry more seed mass (HippoRAG)."""
        return 1.0 / (1.0 + math.log1p(len(self.neighbors(node))))

    def ppr_power(self, seeds: dict[int, float], damping: float = 0.85,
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

    def ppr_push(self, seeds: dict[int, float], damping: float = 0.85,
                 epsilon: float = 1.0e-6, max_pushes: int = 200_000) -> dict[int, float]:
        """Approximate Personalized PageRank via local residual push.

        This keeps query-time work proportional to the neighborhood touched by
        the seed set instead of the whole graph. Returned mass is normalized so
        callers can rank it the same way as power-iteration PPR.
        """
        total = sum(seeds.values())
        if total <= 0:
            return {}
        alpha = 1.0 - damping
        residual: dict[int, float] = defaultdict(float)
        reserve: dict[int, float] = defaultdict(float)
        for n, v in seeds.items():
            if v > 0:
                residual[n] += v / total

        def threshold(node: int) -> float:
            return epsilon * max(self.wdeg.get(node, 1.0), 1.0)

        pq: list[tuple[float, int]] = []
        for n, v in residual.items():
            heapq.heappush(pq, (-(v / max(self.wdeg.get(n, 1.0), 1.0)), n))

        pushes = 0
        while pq and pushes < max_pushes:
            _priority, n = heapq.heappop(pq)
            rn = residual.get(n, 0.0)
            if rn <= threshold(n):
                continue
            residual[n] = 0.0
            nbrs = self.neighbors(n)
            if not nbrs:
                reserve[n] += rn
                continue
            reserve[n] += alpha * rn
            wd = self.wdeg[n]
            spread = damping * rn
            for m, w in nbrs:
                add = spread * (w / wd)
                residual[m] += add
                if residual[m] > threshold(m):
                    heapq.heappush(pq, (-(residual[m] / max(self.wdeg.get(m, 1.0), 1.0)), m))
            pushes += 1

        # Remaining residual is below the requested precision (or the push cap).
        # Fold it in before normalization so callers do not see lost mass.
        for n, v in residual.items():
            if v > 0:
                reserve[n] += v
        norm = sum(reserve.values())
        if norm <= 0:
            return {}
        return {n: v / norm for n, v in reserve.items() if v > 0}

    def ppr(self, seeds: dict[int, float], damping: float = 0.85,
            max_iter: int = 40, tol: float = 1.0e-8) -> dict[int, float]:
        """Personalized PageRank using local-push approximation for scale."""
        return self.ppr_push(seeds, damping=damping, epsilon=max(tol, 1.0e-6),
                             max_pushes=max(1_000, max_iter * 5_000))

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
            for m, w in self.neighbors(n):
                nd = d + 1.0 / max(w, 0.05)
                if nd < dist.get(m, math.inf):
                    dist[m] = nd
                    prev[m] = n
                    heapq.heappush(pq, (nd, m))
        return None

    def neighbors(self, node: int) -> list[tuple[int, float]]:
        self._ensure(node)
        return self.adj.get(node, [])

    def edge_info(self, a: int, b: int) -> list[tuple[str, str, float]]:
        self._ensure(a)
        return self.relations.get((a, b), []) or self.relations.get((b, a), [])

    def oriented(self, a: int, b: int) -> list[tuple[int, int, str, str, float]]:
        """Edge facts with true stored direction: (src, dst, rel, conf, score)."""
        self._ensure(a)
        out = [(a, b, rel, conf, sc) for rel, conf, sc in self.relations.get((a, b), [])]
        out += [(b, a, rel, conf, sc) for rel, conf, sc in self.relations.get((b, a), [])]
        return out

    def top_by_degree(self, k: int = 10) -> list[tuple[int, int]]:
        if self.lazy:
            rows = self._store.conn.execute(
                "SELECT n, SUM(c) FROM ("
                "SELECT src AS n, COUNT(*) AS c FROM edges GROUP BY src "
                "UNION ALL SELECT dst AS n, COUNT(*) AS c FROM edges GROUP BY dst"
                ") GROUP BY n ORDER BY SUM(c) DESC LIMIT ?", (k,)).fetchall()
            return [(r[0], r[1]) for r in rows]
        return sorted(((n, len(nb)) for n, nb in self.adj.items()),
                      key=lambda t: -t[1])[:k]

    def global_pagerank(self, damping: float = 0.85, max_iter: int = 20) -> dict[int, float]:
        """Uniform-restart PageRank over the whole adjacency, by power iteration.

        Not the local-push approximation: with every node seeded, each node's
        1/N share sits below the push threshold (epsilon * degree) once a map
        has ~1M nodes, no push happens and every node scores 1/N (the kernel
        map's CENTRAL listed the first fifty node ids). Twenty iterations bound
        the error at about 0.85**20 ~ 4%, enough to order a top-k. Empty on a
        lazy graph (no adjacency): the build stores the top instead.
        """
        nodes = list(self.adj)
        if not nodes:
            return {}
        return self.ppr_power({n: 1.0 for n in nodes}, damping, max_iter)
