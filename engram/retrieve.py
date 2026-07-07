"""Hybrid retrieval: BM25 seeding -> personalized PageRank -> passage ranking
-> token-budgeted context pack with citations.

This is engram's answer to graphify's depth-2 BFS. PPR is multi-hop by
construction, seed mass is specificity-weighted (rare symbols matter more),
and the output contains *actual source passages*, not just node labels.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from .graphops import Graph
from .ids import subtokens
from .store import Store

CHARS_PER_TOKEN = 4
ALPHA_PPR = 0.65          # node graph relevance
BETA_BM25 = 0.35          # chunk lexical relevance
SEED_BONUS = 0.3          # a seed node's own implementation is the best evidence
TEST_PENALTY = 0.5        # test files support answers, they rarely ARE the answer
MAX_PASSAGE_LINES = 40    # keep single passages from eating the whole budget
# fixture/vendored copies shadow the real implementation; demote, never drop
_DEMOTED_PATH_MARKERS = ("test", "fixture", "example", "sample", "vendor",
                         "third_party", "mock", "demo")
# queries about intent/history should surface commit-message chunks;
# "how does X work" queries should not be polluted by them
_WHY_TERMS = {"why", "history", "changed", "change", "changes", "reason",
              "who", "when", "introduced", "originally", "decision", "wrote",
              "evolved", "refactored", "broke", "regression"}


@dataclass
class Passage:
    file: str
    line_start: int
    line_end: int
    text: str
    node_key: str | None
    node_name: str | None
    score: float
    why: str                  # "seed", "graph", "lexical"


@dataclass
class EvidenceEdge:
    src: str
    dst: str
    relation: str
    confidence: str
    score: float


@dataclass
class Answer:
    question: str
    seeds: list[str] = field(default_factory=list)
    passages: list[Passage] = field(default_factory=list)
    edges: list[EvidenceEdge] = field(default_factory=list)
    communities: list[str] = field(default_factory=list)
    cautions: list[str] = field(default_factory=list)
    intent: list[str] = field(default_factory=list)
    note: str = ""

    def to_json(self) -> str:
        return json.dumps({
            "question": self.question,
            "seeds": self.seeds,
            "passages": [vars(p) for p in self.passages],
            "edges": [vars(e) for e in self.edges],
            "communities": self.communities,
            "cautions": self.cautions,
            "intent": self.intent,
            "note": self.note,
        }, indent=2, ensure_ascii=False)

    def render(self, budget_tokens: int = 2500) -> str:
        budget_chars = budget_tokens * CHARS_PER_TOKEN
        out: list[str] = []
        if self.note:
            out.append(f"note: {self.note}")
        if self.seeds:
            out.append("SEEDS: " + ", ".join(self.seeds[:8]))
        if self.communities:
            out.append("COMMUNITIES: " + "; ".join(self.communities[:5]))
        if self.intent:
            out.append("INTENT:")
            out.extend(f"  {line}" for line in self.intent[:6])
        if self.cautions:
            out.append("CAUTIONS:")
            out.extend(f"  {c}" for c in self.cautions[:6])
        used = sum(len(s) for s in out)
        # passages are the payload: they get at least 70% of the budget
        n_shown = 0
        if self.passages:
            out.append("\nPASSAGES:")
            passage_budget = used + int(budget_chars * 0.7)
            for p in self.passages:
                head = f"\n--- {p.file}:{p.line_start}-{p.line_end}" + (
                    f" ({p.node_name})" if p.node_name else "") + f" [{p.why} {p.score:.3f}]"
                text = p.text
                plines = text.splitlines()
                if len(plines) > MAX_PASSAGE_LINES:
                    text = "\n".join(plines[:MAX_PASSAGE_LINES]) + \
                        f"\n... ({len(plines) - MAX_PASSAGE_LINES} more lines at {p.file}:{p.line_start + MAX_PASSAGE_LINES})"
                block = head + "\n" + text
                if used + len(block) > passage_budget and n_shown:
                    break
                out.append(block)
                used += len(block)
                n_shown += 1
        if self.edges:
            out.append("\nRELATIONS:")
            for e in self.edges:
                line = f"  {e.src} --{e.relation} [{e.confidence} {e.score:.2f}]--> {e.dst}"
                if used + len(line) > budget_chars:
                    break
                out.append(line)
                used += len(line)
        if n_shown < len(self.passages):
            out.append(f"\n... {len(self.passages) - n_shown} more passages held back "
                       f"at ~{budget_tokens} tokens — raise --budget for more")
        return "\n".join(out)


def _query_terms(question: str) -> list[str]:
    toks = subtokens(question)
    stop = {"the", "and", "for", "with", "from", "this", "that", "how", "does",
            "what", "why", "where", "when", "who", "are", "was", "can", "into",
            "them", "then", "its", "have", "has", "been", "will", "would", "you"}
    seen: dict[str, None] = {}
    for t in toks:
        if t not in stop and len(t) >= 2:
            seen.setdefault(t, None)
    return list(seen)


class Retriever:
    def __init__(self, store: Store, graph: Graph | None = None):
        self.store = store
        self.graph = graph or Graph(store)

    # -- seeding ------------------------------------------------------------
    def _seed_nodes(self, terms: list[str]) -> dict[int, float]:
        node_hits = self.store.search_nodes(terms, limit=40)
        seeds: dict[int, float] = {}
        for nid, bm25 in node_hits:
            seeds[nid] = max(seeds.get(nid, 0.0), bm25)
        # chunks vote for their owning nodes too (catches body-only matches)
        for cid, bm25 in self.store.search_chunks(terms, limit=60):
            row = self.store.conn.execute(
                "SELECT node_id FROM chunks WHERE id=?", (cid,)).fetchone()
            if row and row["node_id"]:
                nid = row["node_id"]
                seeds[nid] = max(seeds.get(nid, 0.0), 0.6 * bm25)
        # specificity weighting: rare nodes carry more restart mass;
        # fixture/test/vendored copies get demoted here too or they hijack PPR
        rows = self.store.get_nodes(list(seeds))
        about_tests = any(t in ("test", "tests", "testing") for t in terms)
        out: dict[int, float] = {}
        for nid, s in seeds.items():
            w = s * self.graph.specificity(nid)
            fp = (rows[nid]["file_path"] or "").lower() if nid in rows else ""
            if not about_tests and any(m in fp for m in _DEMOTED_PATH_MARKERS):
                w *= TEST_PENALTY
            out[nid] = w
        return out

    # -- main query -----------------------------------------------------------
    def query(self, question: str, top_nodes: int = 25,
              max_passages: int = 12) -> Answer:
        ans = Answer(question)
        terms = _query_terms(question)
        if not terms:
            ans.note = "no usable query terms"
            return ans
        seeds = self._seed_nodes(terms)
        if not seeds:
            ans.note = ("no matching nodes for: " + " ".join(terms[:10])
                        + " — the corpus may not cover this topic")
            return ans

        ppr = self.graph.ppr(seeds)
        ranked = sorted(ppr.items(), key=lambda kv: -kv[1])[:top_nodes]
        node_rows = self.store.get_nodes([nid for nid, _ in ranked])
        seed_ids = set(sorted(seeds, key=lambda n: -seeds[n])[:8])
        ans.seeds = [node_rows[n]["key"] for n, _s in ranked if n in seed_ids and n in node_rows][:8]

        # passages: chunks of top nodes, hybrid-scored
        chunk_bm25 = dict(self.store.search_chunks(terms, limit=200))
        max_ppr = ranked[0][1] if ranked else 1.0
        max_bm = max(chunk_bm25.values(), default=1.0)
        about_tests = any(t in ("test", "tests", "testing") for t in terms)
        why_intent = any(t in _WHY_TERMS for t in terms)
        # rank-based PPR normalization: robust when one hub soaks up the mass
        rank_pos = {nid: i for i, (nid, _s) in enumerate(ranked)}
        cand: list[tuple[float, str, object]] = []
        caution_lines: list[tuple[int, str]] = []
        seen_chunks: set[int] = set()
        for r in self.store.chunks_for_nodes([nid for nid, _ in ranked]):
            if r["id"] in seen_chunks:
                continue
            seen_chunks.add(r["id"])
            if r["kind"] == "caution":
                caution_lines.append((rank_pos.get(r["node_id"], top_nodes), r["text"]))
                continue
            nid = r["node_id"]
            # skip tiny file-level docstring stubs; keep small functions
            nrow_k = node_rows.get(nid)
            if (r["kind"] != "history"
                    and nrow_k and nrow_k["kind"] in ("module", "document", "config")
                    and r["line_end"] - r["line_start"] < 4):
                continue
            p_score = 1.0 - rank_pos.get(nid, top_nodes) / max(top_nodes, 1)
            b_score = (chunk_bm25.get(r["id"], 0.0) / max_bm) if max_bm else 0.0
            score = ALPHA_PPR * p_score + BETA_BM25 * b_score
            if nid in seed_ids:
                score += SEED_BONUS
            if r["kind"] == "history":
                score *= 1.4 if why_intent else 0.45
            elif r["kind"] == "correction":
                score += 0.6   # recorded ground truth outranks everything
            elif r["kind"] == "note":
                score += 0.25  # recorded lore beats an ordinary passage
            fp = r["file_path"].lower()
            if not about_tests and any(m in fp for m in _DEMOTED_PATH_MARKERS):
                score *= TEST_PENALTY
            why = (r["kind"] if r["kind"] in ("history", "note", "correction")
                   else "seed" if nid in seed_ids
                   else "lexical" if b_score > p_score else "graph")
            cand.append((score, why, r))
        caution_lines.sort(key=lambda t: t[0])
        ans.cautions = [text for _rank, text in caution_lines[:6]]
        # lexical-only chunks not attached to top nodes still deserve a shot
        stray = [cid for cid in chunk_bm25 if cid not in seen_chunks]
        for cid, row in self.store.get_chunks(stray[:40]).items():
            if row["kind"] == "caution":
                continue
            b_score = chunk_bm25[cid] / max_bm if max_bm else 0.0
            score = BETA_BM25 * b_score
            if row["kind"] == "history":
                score *= 1.4 if why_intent else 0.45
            elif row["kind"] == "correction":
                score += 0.6
            elif row["kind"] == "note":
                score += 0.25
            why = row["kind"] if row["kind"] in ("history", "note", "correction") \
                else "lexical"
            cand.append((score, why, row))

        cand.sort(key=lambda t: -t[0])
        per_file: dict[str, int] = {}
        seen_names: dict[str, int] = {}
        seen_bodies: set[int] = set()
        for score, why, r in cand:
            if len(ans.passages) >= max_passages:
                break
            f = r["file_path"]
            if per_file.get(f, 0) >= 4:  # diversity guard
                continue
            # generated/vendored copies carry byte-identical bodies (e.g. one
            # commit touching 20 generated files); show the content once
            body = hash("\n".join(r["text"].splitlines()[1:]) or r["text"])
            if body in seen_bodies:
                continue
            seen_bodies.add(body)
            nrow = node_rows.get(r["node_id"]) if r["node_id"] else None
            # same-named symbol from another file = likely a vendored/fixture
            # copy; the best-ranked one stays, duplicates go to the back half
            name = nrow["name"] if nrow else None
            if name:
                if seen_names.get(name, 0) >= 2:
                    continue
                seen_names[name] = seen_names.get(name, 0) + 1
            per_file[f] = per_file.get(f, 0) + 1
            ans.passages.append(Passage(
                f, r["line_start"], r["line_end"], r["text"],
                nrow["key"] if nrow else None, name,
                round(score, 4), why))

        # relation evidence among top nodes (true stored direction)
        top_set = {nid for nid, _ in ranked}
        emitted: set[tuple[int, int]] = set()
        for nid, _s in ranked:
            for m, _w in self.graph.neighbors(nid):
                if m in top_set and (nid, m) not in emitted and (m, nid) not in emitted:
                    emitted.add((nid, m))
                    for sa, sb, rel, conf, score in self.graph.oriented(nid, m)[:1]:
                        a = node_rows.get(sa)
                        b = node_rows.get(sb)
                        if a and b:
                            ans.edges.append(EvidenceEdge(
                                a["key"], b["key"], rel, conf, score))
        ans.edges.sort(key=lambda e: -e.score)
        ans.edges = ans.edges[:30]

        # intent annotations: trap scores and owners for the files involved
        seen_files: list[str] = []
        for p in ans.passages:
            if p.file not in seen_files:
                seen_files.append(p.file)
        for f in seen_files[:5]:
            g = self._file_git_meta(f)
            if not g:
                continue
            bits = [f"{g.get('commits', 0)} commits"]
            if g.get("fix_commits"):
                bits.append(f"{g['fix_commits']} fixes")
            if g.get("trap_score") and g["trap_score"] >= 0.35:
                bits.append(f"TRAP score {g['trap_score']}")
            if g.get("owners"):
                bits.append("owners: " + ", ".join(g["owners"]))
            ans.intent.append(f"{f}: " + ", ".join(bits))

        # community context for the top nodes
        comm_ids = {node_rows[n]["community"] for n, _ in ranked[:10]
                    if n in node_rows and node_rows[n]["community"] is not None}
        for c in sorted(comm_ids)[:4]:
            row = self.store.conn.execute(
                "SELECT label, size, summary FROM communities WHERE id=?", (c,)).fetchone()
            if row:
                ans.communities.append(f"{row['label']} ({row['size']} nodes: {row['summary']})")

        # experience layer: every query is logged so outcomes can teach
        from .memory import log_query
        try:
            log_query(self.store, question, ans.seeds,
                      [p.file for p in ans.passages])
        except Exception:
            pass  # memory must never break retrieval
        return ans

    def _best_node(self, name: str) -> int | None:
        """Single-node lookup with the same test/fixture demotion as query()."""
        hits = self.store.search_nodes(_query_terms(name), limit=8)
        if not hits:
            return None
        rows = self.store.get_nodes([nid for nid, _s in hits])
        for nid, _s in hits:
            fp = (rows[nid]["file_path"] or "").lower() if nid in rows else ""
            if not any(m in fp for m in _DEMOTED_PATH_MARKERS):
                return nid
        return hits[0][0]

    def _file_git_meta(self, path: str) -> dict | None:
        nid = self.store.node_id(path)
        if nid is None:
            return None
        row = self.store.conn.execute(
            "SELECT meta FROM nodes WHERE id=?", (nid,)).fetchone()
        if not row or not row["meta"]:
            return None
        return json.loads(row["meta"]).get("git")

    # -- why: intent and history of one symbol -----------------------------------
    def why(self, name: str) -> str:
        from pathlib import Path
        from .gitmine import symbol_log

        nid = self._best_node(name)
        if nid is None:
            return f"no node matching {name!r}"
        r = self.store.get_nodes([nid])[nid]
        rel, ls, le = r["file_path"], r["line_start"], r["line_end"]
        out = [f"WHY {r['key']}  ({rel}:{ls}-{le})"]
        if r["meta"]:
            oc = json.loads(r["meta"]).get("observed_calls")
            if oc:
                out.append(f"runtime: called {oc}x in observed runs")

        root = self.store.get_meta("root")
        if root and rel:
            log = symbol_log(Path(root), rel, ls or 0, le or 0)
            if log:
                out.append("\nline-precise history (git log -L):")
                out.extend(f"  {l}" for l in log)

        g = self._file_git_meta(rel) if rel else None
        if g:
            line = (f"\nfile intent: {g.get('commits', 0)} commits, "
                    f"{g.get('fix_commits', 0)} fixes")
            if g.get("trap_score") is not None:
                line += f", trap score {g['trap_score']}"
            if g.get("owners"):
                line += f" — owners: {', '.join(g['owners'])}"
            out.append(line)

        if rel:
            fid = self.store.node_id(rel)
            if fid is not None:
                partners = []
                for e in self.store.conn.execute(
                        "SELECT e.score, a.key ak, b.key bk FROM edges e "
                        "JOIN nodes a ON e.src=a.id JOIN nodes b ON e.dst=b.id "
                        "WHERE e.relation='co_changes' AND (e.src=? OR e.dst=?) "
                        "ORDER BY e.score DESC LIMIT 5", (fid, fid)):
                    other = e["bk"] if e["ak"] == rel else e["ak"]
                    partners.append(f"  {other}  (co-change score {e['score']:.2f})")
                if partners:
                    out.append("\nchanges together with (no structural edge — "
                               "hidden coupling):")
                    out.extend(partners)

        cautions = [c["text"] for c in self.store.conn.execute(
            "SELECT text FROM chunks WHERE kind='caution' AND node_id=? LIMIT 6",
            (nid,))]
        if not cautions and rel and ls and le:
            fid = self.store.file_id(rel)
            cautions = [c["text"] for c in self.store.conn.execute(
                "SELECT text FROM chunks WHERE kind='caution' AND file_id=? "
                "AND line_start BETWEEN ? AND ? LIMIT 6", (fid, ls, le))]
        if cautions:
            out.append("\ncautions in this code:")
            out.extend(f"  {c}" for c in cautions)

        if len(out) == 1:
            out.append("no recorded history for this symbol "
                       "(not a git repo, or file untracked)")
        return "\n".join(out)

    # -- overview (global / abstract questions) ---------------------------------
    def overview(self) -> str:
        s = self.store
        lines = [f"corpus: {s.node_count()} nodes, {s.edge_count()} edges"]
        pr = self.graph.global_pagerank()
        top = sorted(pr.items(), key=lambda kv: -kv[1])[:12]
        rows = s.get_nodes([n for n, _ in top])
        lines.append("\nCENTRAL (global PageRank):")
        for nid, score in top:
            r = rows.get(nid)
            if r:
                lines.append(f"  {r['key']}  [{r['kind']}]  pr={score:.4f}")
        lines.append("\nCOMMUNITIES:")
        for row in s.conn.execute(
                "SELECT id, label, size, cohesion, summary FROM communities "
                "ORDER BY size DESC LIMIT 12"):
            lines.append(f"  [{row['id']}] {row['label']} — {row['size']} nodes, "
                         f"cohesion {row['cohesion']:.3f}: {row['summary']}")

        from .boundary import entrypoints
        eps = entrypoints(s)
        if eps:
            lines.append("\nENTRY POINTS (where execution comes in):")
            lines.extend(f"  {key}  [{desc}]" for key, desc in eps[:12])
        ext = s.conn.execute(
            "SELECT n.name, COUNT(e.id) deg FROM nodes n "
            "LEFT JOIN edges e ON e.dst=n.id WHERE n.kind='external' "
            "GROUP BY n.id ORDER BY deg DESC LIMIT 12").fetchall()
        if ext:
            lines.append("\nEXTERNAL DEPENDENCIES (system boundary):")
            lines.append("  " + ", ".join(f"{r['name']} ({r['deg']})" for r in ext))
        env = s.conn.execute(
            "SELECT n.name, COUNT(e.id) deg FROM nodes n "
            "LEFT JOIN edges e ON e.dst=n.id WHERE n.kind='envvar' "
            "GROUP BY n.id ORDER BY deg DESC LIMIT 12").fetchall()
        if env:
            lines.append("\nENVIRONMENT VARIABLES read by the code:")
            lines.append("  " + ", ".join(f"{r['name']} ({r['deg']})" for r in env))
        return "\n".join(lines)

    def explain(self, name: str) -> str:
        nid = self._best_node(name)
        if nid is None:
            return f"no node matching {name!r}"
        rows = self.store.get_nodes([nid])
        r = rows[nid]
        out = [f"NODE {r['key']}",
               f"  kind: {r['kind']}   file: {r['file_path']}:{r['line_start']}-{r['line_end']}"]
        if r["signature"]:
            out.append(f"  signature: {r['signature']}")
        if r["meta"]:
            oc = json.loads(r["meta"]).get("observed_calls")
            if oc:
                out.append(f"  runtime: called {oc}x in observed runs")
        if r["doc"]:
            out.append(f"  doc: {r['doc'][:300]}")
        if r["community"] is not None:
            c = self.store.conn.execute(
                "SELECT label FROM communities WHERE id=?", (r["community"],)).fetchone()
            if c:
                out.append(f"  community: {c['label']}")
        nbrs = sorted(self.graph.neighbors(nid), key=lambda t: -t[1])[:25]
        nrows = self.store.get_nodes([m for m, _w in nbrs])
        out.append("  connections:")
        for m, _w in nbrs:
            mr = nrows.get(m)
            if not mr:
                continue
            for sa, _sb, rel, conf, score in self.graph.oriented(nid, m)[:1]:
                arrow = f"--{rel} [{conf} {score:.2f}]-->" if sa == nid else \
                    f"<--{rel} [{conf} {score:.2f}]--"
                out.append(f"    {arrow} {mr['key']}")
        return "\n".join(out)

    def path(self, a: str, b: str) -> str:
        ha = self.store.search_nodes(_query_terms(a), limit=1)
        hb = self.store.search_nodes(_query_terms(b), limit=1)
        if not ha or not hb:
            missing = a if not ha else b
            return f"no node matching {missing!r}"
        p = self.graph.shortest_path(ha[0][0], hb[0][0])
        if not p:
            return f"no path between {a!r} and {b!r}"
        rows = self.store.get_nodes(p)
        out = [f"path ({len(p) - 1} hops):"]
        for i, nid in enumerate(p):
            r = rows.get(nid)
            label = r["key"] if r else str(nid)
            if i < len(p) - 1:
                info = self.graph.oriented(nid, p[i + 1])
                if info:
                    sa, _sb, rel, conf, _sc = info[0]
                    arrow = f"--{rel} [{conf}]-->" if sa == nid else f"<--{rel} [{conf}]--"
                else:
                    arrow = "---"
                out.append(f"  {label} {arrow}")
            else:
                out.append(f"  {label}")
        return "\n".join(out)
