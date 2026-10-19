"""Hybrid retrieval: BM25 seeding -> personalized PageRank -> passage ranking
-> token-budgeted context pack with citations.

This is engram's answer to graphify's depth-2 BFS. PPR is multi-hop by
construction, seed mass is specificity-weighted (rare symbols matter more),
and the output contains *actual source passages*, not just node labels.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field

from .freshness import describe as describe_map
from .graphops import Graph
from .ids import subtokens
from .store import Store

CHARS_PER_TOKEN = 4
ALPHA_PPR = 0.65          # node graph relevance
BETA_BM25 = 0.35          # chunk lexical relevance
SEED_BONUS = 0.3          # a seed node's own implementation is the best evidence
ANCHOR_BONUS = 0.9        # a symbol named verbatim in the question: its
                          # definition and edges MUST be in the pack (the
                          # `explain` guarantee folded into `query`)
MAX_ANCHORS = 3
TEST_PENALTY = 0.5        # test files support answers, they rarely ARE the answer
DOC_PENALTY = 0.4         # prose describing code loses to the code itself,
                          # unless the query asks for documentation
MAX_PASSAGE_LINES = 40    # keep single passages from eating the whole budget
MAX_EXPANSION_TERMS = 8
# fixture/vendored copies shadow the real implementation; demote, never drop
_DEMOTED_PATH_MARKERS = ("test", "fixture", "example", "sample", "vendor",
                         "third_party", "mock", "demo")
# doc/section nodes are lexically dense hubs in exactly the vocabulary bug
# reports use; without a docs-seeking term in the query they must not outrank
# the source they describe. Uniform multiplier: ranking inside an all-docs
# corpus is unchanged. (Hypothesis from the SWE-bench Lite v1 run — see
# bench/swe/BENCHMARK-SWE.md.)
_DOC_TERMS = {"doc", "docs", "documentation", "readme", "tutorial", "guide",
              "manual", "changelog"}
_DOC_EXTS = (".md", ".rst", ".txt")
# queries about intent/history should surface commit-message chunks;
# "how does X work" queries should not be polluted by them
_WHY_TERMS = {"why", "history", "changed", "change", "changes", "reason",
              "who", "when", "introduced", "originally", "decision", "wrote",
              "evolved", "refactored", "broke", "regression"}
_STOP_TERMS = {"the", "and", "for", "with", "from", "this", "that", "how", "does",
               "what", "why", "where", "when", "who", "are", "was", "can", "into",
               "them", "then", "its", "have", "has", "been", "will", "would", "you",
               "use", "uses", "used", "using", "code", "impl", "implementation"}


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
    status: list[str] = field(default_factory=list)
    note: str = ""
    map: str = ""             # freshness label (freshness.describe)

    def to_json(self) -> str:
        return json.dumps({
            "map": self.map,
            "question": self.question,
            "seeds": self.seeds,
            "passages": [vars(p) for p in self.passages],
            "edges": [vars(e) for e in self.edges],
            "communities": self.communities,
            "cautions": self.cautions,
            "intent": self.intent,
            "status": self.status,
            "note": self.note,
        }, indent=2, ensure_ascii=False)

    def render(self, budget_tokens: int = 2500) -> str:
        status_block = ""
        if self.status:
            status_block = ("\nEPISTEMIC STATUS (treat this answer as leads, "
                            "verify before trusting):\n"
                            + "\n".join(f"  {l}" for l in self.status))
        # status and the map label are part of the budget, not riders on top
        budget_chars = (budget_tokens * CHARS_PER_TOKEN - len(status_block)
                        - len(self.map))
        out: list[str] = []
        if self.map:
            out.append(self.map)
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
        used = sum(len(s) for s in out) - len(self.map)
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
        if status_block:
            out.append(status_block)
        return "\n".join(out)


def _query_terms(question: str) -> list[str]:
    toks = subtokens(question)
    seen: dict[str, None] = {}
    for t in toks:
        if t not in _STOP_TERMS and len(t) >= 2:
            seen.setdefault(t, None)
    return list(seen)


class Retriever:
    def __init__(self, store: Store, graph: Graph | None = None):
        self.store = store
        self.graph = graph or Graph(store)

    # -- anchors ------------------------------------------------------------
    def _anchor_nodes(self, question: str) -> list[int]:
        """Nodes whose exact name appears verbatim in the question.

        Case-sensitive identifier match, skipping ambiguous names (>3 nodes
        share it). Comprehension-audit v1 showed symbol-anchored questions
        failing because the symbol's own definition lost the rank fight.
        """
        idents = {t for t in re.findall(r"[A-Za-z_][A-Za-z0-9_]{3,}", question)
                  if t.lower() not in _STOP_TERMS}
        found: list[int] = []
        for ident in sorted(idents):
            rows = self.store.conn.execute(
                "SELECT id FROM nodes WHERE name = ? AND kind NOT IN "
                "('document', 'section', 'config') LIMIT 4",
                (ident,)).fetchall()
            if 1 <= len(rows) <= 3:
                found.extend(r["id"] for r in rows)
        return found[:MAX_ANCHORS]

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
        about_docs = any(t in _DOC_TERMS for t in terms)
        out: dict[int, float] = {}
        for nid, s in seeds.items():
            w = s * self.graph.specificity(nid)
            fp = (rows[nid]["file_path"] or "").lower() if nid in rows else ""
            if not about_tests and any(m in fp for m in _DEMOTED_PATH_MARKERS):
                w *= TEST_PENALTY
            if not about_docs and nid in rows \
                    and rows[nid]["kind"] in ("document", "section"):
                w *= DOC_PENALTY
            out[nid] = w
        return out

    def _expand_terms(self, terms: list[str]) -> list[str]:
        """One-pass RM3-style pseudo-relevance feedback.

        Original terms stay first. Expansion terms come from the highest BM25
        chunks for the original query; they are intentionally few and
        down-streamed through the normal BM25/PPR machinery instead of becoming
        a separate ranking system.
        """
        if len(terms) >= 8:
            return terms
        top = self.store.search_chunks(terms, limit=8)
        if not top:
            return terms
        chunks = self.store.get_chunks([cid for cid, _score in top])
        original = set(terms)
        scores: dict[str, float] = {}
        for rank, (cid, bm25) in enumerate(top):
            row = chunks.get(cid)
            if row is None:
                continue
            weight = max(bm25, 0.01) / (1.0 + rank)
            seen_in_chunk: set[str] = set()
            for tok in subtokens(row["text"]):
                if len(tok) < 3 or tok in original or tok in _STOP_TERMS:
                    continue
                # Very long generated identifiers tend to be local noise.
                if len(tok) > 32:
                    continue
                seen_in_chunk.add(tok)
            for tok in seen_in_chunk:
                # Mild IDF approximation from the FTS index: terms that hit
                # too many chunks are weak expansion candidates.
                df = len(self.store.search_chunks([tok], limit=16))
                scores[tok] = scores.get(tok, 0.0) + weight / (1.0 + 0.15 * df)
        extra = [t for t, _s in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
                 [:MAX_EXPANSION_TERMS]]
        return terms + extra

    # -- main query -----------------------------------------------------------
    def query(self, question: str, top_nodes: int = 25,
              max_passages: int = 12) -> Answer:
        started = time.perf_counter()
        ans = Answer(question, map=describe_map(self.store))
        terms = _query_terms(question)
        if not terms:
            ans.note = "no usable query terms"
            self._record_query_ms(started)
            return ans
        search_terms = self._expand_terms(terms)
        seeds = self._seed_nodes(search_terms)
        if not seeds:
            ans.note = ("no matching nodes for: " + " ".join(terms[:10])
                        + " — the corpus may not cover this topic")
            self._record_query_ms(started)
            return ans

        ppr = self.graph.ppr(seeds)
        ranked = sorted(ppr.items(), key=lambda kv: -kv[1])[:top_nodes]
        anchors = set(self._anchor_nodes(question))
        fetch_ids = list(dict.fromkeys([nid for nid, _ in ranked]
                                       + sorted(anchors)))
        node_rows = self.store.get_nodes(fetch_ids)
        seed_ids = set(sorted(seeds, key=lambda n: -seeds[n])[:8])
        ans.seeds = [node_rows[n]["key"] for n, _s in ranked if n in seed_ids and n in node_rows][:8]

        # passages: chunks of top nodes, hybrid-scored
        chunk_bm25 = dict(self.store.search_chunks(search_terms, limit=200))
        max_ppr = ranked[0][1] if ranked else 1.0
        max_bm = max(chunk_bm25.values(), default=1.0)
        about_tests = any(t in ("test", "tests", "testing") for t in terms)
        about_docs = any(t in _DOC_TERMS for t in terms)
        why_intent = any(t in _WHY_TERMS for t in terms)
        # rank-based PPR normalization: robust when one hub soaks up the mass
        rank_pos = {nid: i for i, (nid, _s) in enumerate(ranked)}
        cand: list[tuple[float, str, object]] = []
        caution_lines: list[tuple[int, str]] = []
        seen_chunks: set[int] = set()
        for r in self.store.chunks_for_nodes(fetch_ids):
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
            if nid in anchors and r["kind"] == "code":
                score += ANCHOR_BONUS
            if r["kind"] == "history":
                score *= 1.4 if why_intent else 0.45
            elif r["kind"] == "correction":
                score += 0.6   # recorded ground truth outranks everything
            elif r["kind"] == "note":
                score += 0.25  # recorded lore beats an ordinary passage
            fp = r["file_path"].lower()
            if not about_tests and any(m in fp for m in _DEMOTED_PATH_MARKERS):
                score *= TEST_PENALTY
            if not about_docs and r["kind"] not in ("note", "correction") \
                    and nrow_k and nrow_k["kind"] in ("document", "section"):
                score *= DOC_PENALTY
            why = (r["kind"] if r["kind"] in ("history", "note", "correction")
                   else "anchor" if nid in anchors
                   else "seed" if nid in seed_ids
                   else "lexical" if b_score > p_score else "graph")
            cand.append((score, why, r))
        # anchors that own no code chunk (classes: their methods own the
        # bodies) still owe the pack a definition card, or "where is X
        # defined" stays unanswerable no matter how good the ranking is
        anchored_chunks = {r["node_id"] for _s, w, r in cand if w == "anchor"}
        for a in sorted(anchors - anchored_chunks):
            nrow = node_rows.get(a)
            if nrow is None or not nrow["file_path"]:
                continue
            card = f"{nrow['kind']} {nrow['name']}"
            if nrow["signature"]:
                card += nrow["signature"]
            card += f" — defined in {nrow['file_path']}:{nrow['line_start']}"
            if nrow["doc"]:
                card += f"\n\"\"\"{nrow['doc']}\"\"\""
            cand.append((ALPHA_PPR + ANCHOR_BONUS, "anchor", {
                "id": -a, "node_id": a, "kind": "code",
                "file_path": nrow["file_path"],
                "line_start": nrow["line_start"],
                "line_end": nrow["line_end"], "text": card,
            }))
        # dependency closure: module constants the anchor passage references
        # ride along, or the passage cannot be simulated ("what does f(x)
        # return" is unanswerable without _WORD_RE's actual pattern)
        anchor_files = sorted({node_rows[a]["file_path"] for a in anchors
                               if a in node_rows and node_rows[a]["file_path"]})
        anchor_text = "\n".join(r["text"] for _s, w, r in cand if w == "anchor")
        if anchor_files and anchor_text:
            qm = ",".join("?" * len(anchor_files))
            consts = {r["id"]: r["name"] for r in self.store.conn.execute(
                f"SELECT n.id, n.name FROM nodes n JOIN files f "
                f"ON n.file_id = f.id WHERE n.kind = 'constant' "
                f"AND f.path IN ({qm})", anchor_files)}
            idents = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", anchor_text))
            wanted = sorted(nid for nid, nm in consts.items()
                            if nm in idents and nid not in anchors)[:6]
            for ch in self.store.chunks_for_nodes(wanted):
                if ch["id"] not in seen_chunks and ch["kind"] == "code":
                    seen_chunks.add(ch["id"])
                    cand.append((ALPHA_PPR + ANCHOR_BONUS - 0.15,
                                 "closure", ch))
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
            elif not about_docs and row["file_path"] \
                    and row["file_path"].lower().endswith(_DOC_EXTS):
                score *= DOC_PENALTY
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

        # anchor edges first: a symbol named in the question gets its direct
        # neighborhood shown in BOTH directions, guaranteed past the cap
        # (comprehension-audit v1: caller questions failed because incoming
        # edges of the asked-about symbol never made the evidence list)
        emitted: set[tuple[int, int]] = set()
        anchor_rows = self.store.get_nodes(
            [m for a in anchors for m, _w in self.graph.neighbors(a)])
        for a in sorted(anchors):
            nbrs = sorted(self.graph.neighbors(a), key=lambda t: -t[1])[:12]
            for m, _w in nbrs:
                if (a, m) in emitted or (m, a) in emitted:
                    continue
                emitted.add((a, m))
                for sa, sb, rel, conf, score in self.graph.oriented(a, m)[:2]:
                    ra = node_rows.get(sa) or anchor_rows.get(sa)
                    rb = node_rows.get(sb) or anchor_rows.get(sb)
                    if ra and rb and rel != "contains":
                        ans.edges.append(EvidenceEdge(
                            ra["key"], rb["key"], rel, conf, score))
        n_anchor_edges = len(ans.edges)

        # relation evidence among top nodes (true stored direction)
        top_set = {nid for nid, _ in ranked}
        rest: list[EvidenceEdge] = []
        for nid, _s in ranked:
            for m, _w in self.graph.neighbors(nid):
                if m in top_set and (nid, m) not in emitted and (m, nid) not in emitted:
                    emitted.add((nid, m))
                    for sa, sb, rel, conf, score in self.graph.oriented(nid, m)[:1]:
                        a = node_rows.get(sa)
                        b = node_rows.get(sb)
                        if a and b:
                            rest.append(EvidenceEdge(
                                a["key"], b["key"], rel, conf, score))
        rest.sort(key=lambda e: -e.score)
        ans.edges.extend(rest)
        ans.edges = ans.edges[:max(30, n_anchor_edges)]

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

        # epistemic status: the answer reports its own evidence quality —
        # a pack is a prior, and the agent A/B showed a confident-looking
        # wrong prior shortens exploration in the wrong direction
        conf_counts: dict[str, int] = {}
        for e in ans.edges:
            conf_counts[e.confidence] = conf_counts.get(e.confidence, 0) + 1
        if ans.edges:
            mix = " / ".join(f"{n} {c}" for c, n in
                             sorted(conf_counts.items(), key=lambda kv: -kv[1]))
            ans.status.append(f"relations: {mix}"
                              + ("" if conf_counts.get("OBSERVED")
                                 else " — none witnessed at runtime"))
        involved = [nid for nid, _ in ranked[:top_nodes]
                    if nid in node_rows
                    and node_rows[nid]["kind"] in ("function", "method")]
        observed = sum(1 for nid in involved
                       if node_rows[nid]["meta"]
                       and json.loads(node_rows[nid]["meta"]).get("observed_calls"))
        if involved:
            ans.status.append(
                f"runtime: {observed} of {len(involved)} involved functions "
                f"ever observed running"
                + ("" if observed else " — static analysis only"))
        contributed = {p.why for p in ans.passages}
        dark = [layer for layer, whys in
                (("git-intent", {"history"}), ("notes", {"note", "correction"}))
                if not (contributed & whys)]
        if dark:
            ans.status.append("layers silent here: " + ", ".join(dark))

        # experience layer: every query is logged so outcomes can teach
        from .memory import log_query
        try:
            log_query(self.store, question, ans.seeds,
                      [p.file for p in ans.passages])
        except Exception:
            pass  # memory must never break retrieval
        self._record_query_ms(started)
        return ans

    def _record_query_ms(self, started: float) -> None:
        try:
            self.store.set_meta("last_query_ms", f"{(time.perf_counter() - started) * 1000.0:.3f}")
        except Exception:
            pass

    def _resolve(self, name: str):
        """Exact key / exact name / qualified name first; full-text only as
        a last resort (see engram/names.py)."""
        from .names import resolve
        return resolve(self.store, name, fuzzy=self._fuzzy_node)

    def _best_node(self, name: str) -> int | None:
        res = self._resolve(name)
        return res.nid if res else None

    def _fuzzy_node(self, name: str) -> int | None:
        """Full-text single-node lookup with the same test/fixture demotion
        as query(). Only reached when no exact or qualified match exists."""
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

    def _co_change_partners(self, rel: str) -> list[str]:
        """Files that repeatedly change with `rel` despite no structural edge."""
        fid = self.store.node_id(rel)
        if fid is None:
            return []
        partners = []
        for e in self.store.conn.execute(
                "SELECT e.score, a.key ak, b.key bk FROM edges e "
                "JOIN nodes a ON e.src=a.id JOIN nodes b ON e.dst=b.id "
                "WHERE e.relation='co_changes' AND (e.src=? OR e.dst=?) "
                "ORDER BY e.score DESC LIMIT 5", (fid, fid)):
            other = e["bk"] if e["ak"] == rel else e["ak"]
            partners.append(f"{other}  (co-change score {e['score']:.2f})")
        return partners

    # -- why: intent and history of one symbol -----------------------------------
    def why(self, name: str) -> str:
        from pathlib import Path
        from .gitmine import symbol_log

        from .names import describe
        res = self._resolve(name)
        if res is None:
            return f"no node matching {name!r}"
        nid = res.nid
        r = self.store.get_nodes([nid])[nid]
        rel, ls, le = r["file_path"], r["line_start"], r["line_end"]
        out = [f"WHY {r['key']}  ({rel}:{ls}-{le})", describe_map(self.store)]
        out.extend(describe(self.store, res, name))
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
            partners = self._co_change_partners(rel)
            if partners:
                out.append("\nchanges together with (no structural edge — "
                           "hidden coupling):")
                out.extend(f"  {p}" for p in partners)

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

        if len(out) == 2:
            out.append("no recorded history for this symbol "
                       "(not a git repo, or file untracked)")
        return "\n".join(out)

    # -- overview (global / abstract questions) ---------------------------------
    def overview(self) -> str:
        s = self.store
        lines = [f"corpus: {s.node_count()} nodes, {s.edge_count()} edges",
                 describe_map(s)]
        # computed at build time over the full graph (pipeline.build); a lazy
        # graph has no adjacency to compute it from at query time
        try:
            top = [(int(n), float(sc)) for n, sc in
                   json.loads(s.get_meta("global_pagerank_top") or "null")][:12]
        except (TypeError, ValueError):
            top = None
        if top is None and not self.graph.lazy:
            pr = self.graph.global_pagerank()
            top = sorted(pr.items(), key=lambda kv: -kv[1])[:12]
        lines.append("\nCENTRAL (global PageRank):")
        if top is None:
            lines.append("  not stored in this map and too big to compute live — "
                         "rebuild with a current engram to get it")
        rows = s.get_nodes([n for n, _ in top or []])
        for nid, score in top or []:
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
        from .names import describe
        res = self._resolve(name)
        if res is None:
            return f"no node matching {name!r}"
        nid = res.nid
        rows = self.store.get_nodes([nid])
        r = rows[nid]
        out = [f"NODE {r['key']}", describe_map(self.store),
               f"  kind: {r['kind']}   file: {r['file_path']}:{r['line_start']}-{r['line_end']}"]
        out.extend(describe(self.store, res, name))
        if r["signature"]:
            out.append(f"  signature: {r['signature']}")
        if r["meta"]:
            meta = json.loads(r["meta"])
            oc = meta.get("observed_calls")
            if oc:
                out.append(f"  runtime: called {oc}x in observed runs")
            if meta.get("config_stub"):
                out.append(f"  config stub: compiled only when {meta['config_stub']} — "
                           f"callers are linked to the real definition first")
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

    # call-direction path: only edges along which control flows from the
    # caller to the callee (a prototype IS its definition, a macro expands
    # to its body, a slot dispatches to what is registered in it)
    _CALL_FORWARD = {"calls": 1.0, "calls_slot": 1.0, "may_call": 0.2,
                     "decl_of": 0.1, "expands": 0.3}
    _CONF_COST = {"OBSERVED": 0.0, "EXTRACTED": 0.0, "INFERRED": 0.5, "AMBIGUOUS": 2.0}
    _CALLABLE_KINDS = {"function", "method", "macro", "slot", "constructor",
                       "modifier", "fallback", "receive"}

    def _call_path(self, src: int, dst: int, max_settled: int = 300_000,
                   confs: tuple[str, ...] = ("OBSERVED", "EXTRACTED", "INFERRED")):
        """Cheapest forward call chain src -> dst: [(node, relation, confidence)]
        (relation/confidence of the edge INTO node; None for src), or None.
        Lower-confidence links cost more, so an EXTRACTED chain wins over a
        shorter AMBIGUOUS one."""
        import heapq
        rels = tuple(self._CALL_FORWARD)
        qm = ",".join("?" * len(rels))
        cq = ",".join("?" * len(confs))
        dist = {src: 0.0}
        prev: dict[int, tuple[int, str, str]] = {}
        pq = [(0.0, src)]
        settled = 0
        while pq:
            d, n = heapq.heappop(pq)
            if n == dst:
                chain, cur = [], dst
                while cur != src:
                    p, rel, conf = prev[cur]
                    chain.append((cur, rel, conf))
                    cur = p
                chain.append((src, None, None))
                return list(reversed(chain))
            if d > dist.get(n, float("inf")):
                continue
            settled += 1
            if settled > max_settled:
                return None
            for r in self.store.conn.execute(
                    f"SELECT dst, relation, confidence FROM edges WHERE src = ? "
                    f"AND relation IN ({qm}) AND confidence IN ({cq})",
                    (n, *rels, *confs)):
                m = r["dst"]
                nd = d + self._CALL_FORWARD[r["relation"]] \
                    + self._CONF_COST.get(r["confidence"], 1.0)
                if nd < dist.get(m, float("inf")):
                    dist[m] = nd
                    prev[m] = (n, r["relation"], r["confidence"])
                    heapq.heappush(pq, (nd, m))
        return None

    @staticmethod
    def _weakest(chain) -> str:
        rank = {"OBSERVED": 0, "EXTRACTED": 1, "INFERRED": 2, "AMBIGUOUS": 3}
        confs = [c for _n, _r, c in chain[1:] if c]
        return max(confs, key=lambda c: rank.get(c, 4)) if confs else "EXTRACTED"

    def _render_call_path(self, chain) -> list[str]:
        rows = self.store.get_nodes([c[0] for c in chain])
        out = []
        for i, (nid, _rel, _conf) in enumerate(chain):
            r = rows.get(nid)
            label = r["key"] if r else str(nid)
            if i < len(chain) - 1:
                _n, rel, conf = chain[i + 1]
                out.append(f"  {label} --{rel} [{conf}]-->")
            else:
                out.append(f"  {label}")
        return out

    def path(self, a: str, b: str, mode: str = "auto") -> str:
        """Path between two entities. mode "calls": call direction only
        (caller -> callee, through slots / prototypes / macros); "any": the
        weighted shortest path over every relation, either direction;
        "auto" (default): "calls" when both ends are callable code."""
        from .names import describe
        ra, rb = self._resolve(a), self._resolve(b)
        if ra is None or rb is None:
            missing = a if ra is None else b
            return f"no node matching {missing!r}"
        notes = describe(self.store, ra, a) + describe(self.store, rb, b)
        label = describe_map(self.store)
        if mode == "auto":
            kinds = {r["kind"] for r in self.store.get_nodes([ra.nid, rb.nid]).values()}
            mode = "calls" if kinds <= self._CALLABLE_KINDS else "any"
        if mode == "calls":
            # only links the map is sure of (EXTRACTED / INFERRED); a chain that
            # needs an AMBIGUOUS guess is reported separately, never as the answer
            chain = self._call_path(ra.nid, rb.nid)
            if chain:
                return "\n".join([f"call path ({len(chain) - 1} hops, caller -> callee, "
                                  f"weakest link: {self._weakest(chain)}):", label]
                                 + notes + self._render_call_path(chain))
            out = [f"no call path from {a!r} to {b!r} over EXTRACTED/INFERRED links "
                   f"(followed: calls, slot dispatch, prototypes, macro expansion)",
                   label] + notes
            amb = self._call_path(ra.nid, rb.nid,
                                  confs=("OBSERVED", "EXTRACTED", "INFERRED", "AMBIGUOUS"))
            if amb:
                out.append(f"a chain exists only through AMBIGUOUS links ({len(amb) - 1} "
                           f"hops) — a guess, verify each [AMBIGUOUS] step:")
                out += self._render_call_path(amb)
            back = self._call_path(rb.nid, ra.nid)
            if back:
                out.append(f"the other direction exists — {b!r} reaches {a!r} "
                           f"({len(back) - 1} hops, weakest link: {self._weakest(back)}):")
                out += self._render_call_path(back)
            p = self.graph.shortest_path(ra.nid, rb.nid)
            if p:
                out.append(f"undirected link ({len(p) - 1} hops; mixes relations and "
                           f"directions — NOT a call chain; `--any` shows it as the answer):")
                out += self._render_any_path(p)
            return "\n".join(out)
        p = self.graph.shortest_path(ra.nid, rb.nid)
        if not p:
            return "\n".join([f"no path between {a!r} and {b!r}", label] + notes)
        return "\n".join([f"path ({len(p) - 1} hops):", label] + notes
                         + self._render_any_path(p))

    def _render_any_path(self, p: list[int]) -> list[str]:
        rows = self.store.get_nodes(p)
        out = []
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
        return out
