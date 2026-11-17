# engram

Turn any codebase or document folder into a persistent, queryable **knowledge
graph** — with retrieval that returns real source passages, not just node names.

- **Zero required dependencies.** Pure Python stdlib (SQLite + FTS5). Optional
  single-wheel tree-sitter backend for 15+ languages.
- **Zero LLM calls to build.** Extraction is deterministic: stdlib `ast` for
  Python; first-class C/C++ and Solidity extractors; tree-sitter or curated
  regex for other languages; structural parsing for Markdown/RST/configs.
- **HippoRAG-class retrieval.** BM25 seeding (porter-stemmed, subtoken-aware)
  → RM3-style query expansion → local-push personalized PageRank over the
  typed graph → hybrid-ranked passages with `file:line` citations, packed to
  a token budget.
- **Honest provenance.** Every edge is `OBSERVED | EXTRACTED | INFERRED |
  AMBIGUOUS` with a confidence score and source location. Resolvers bail
  rather than guess; witnessed beats parsed beats inferred.
- **Per-answer epistemic status.** Every query pack ends with its own
  evidence report: the extracted/inferred/observed mix of its relations,
  how many involved functions were ever seen running, and which knowledge
  layers stayed silent — a pack is a prior, and the answer says how much
  to trust it.

## Quick start

```bash
pip install -e .                  # zero deps; add '.[treesitter]' for AST on JS/TS/Go/Rust/...
engram build ~/my-project         # first build; re-runs are incremental (content-hash)
engram query "how does login validate the token?"
engram query "..." --json         # machine-readable, for agents
engram explain TokenValidator     # node card: location, signature, all edges
engram why charge                 # intent: line-precise git log, trap score,
                                  #   hidden co-change coupling, HACK/FIXME cautions
engram impact charge              # blast radius: reverse dependency closure,
                                  #   entry points reached, hidden coupling
engram path login check_signature # weighted shortest path
engram overview                   # PageRank-central nodes + community map
engram report                     # REPORT.md audit (provenance stats, bridges)
engram viz                        # self-contained interactive graph.html
engram export json|graphml|cypher|dot
engram observe -- pytest -q       # run anything under the tracer; observed calls
                                  #   flow back into the graph as OBSERVED edges
engram blindspots                 # self-audit: what the graph does NOT see
engram orient                     # compact project model + important unknowns
engram serve                      # MCP stdio server: query, graph, orientation, model,
                                  #   notes, and experience tools
engram watch ~/my-project         # poll + incremental rebuild
```

Everything extracted lives in `<root>/.engram/engram.db` (SQLite, WAL). Durable
agent reasoning and examination history live beside it in `ledger.db`. Requires
SQLite ≥ 3.43 (Python 3.11+ on any 2023+ distro is fine).

## Persistent project understanding

`engram orient` starts an agent with purpose, components, main workflows,
boundaries, declared commands, and important unknowns. Every item has a stable
ID; `engram orient --show ID` expands its evidence and relationships without
putting the whole model in the initial context.

The agent—not Engram—authors architectural understanding. Claims and gaps are
stored separately from extracted graph facts, with explicit evidence links:

```bash
engram model claim --kind responsibility --about TokenValidator \
  --text "owns token signature validation" --evidence pkg/helper.py:36-43
engram model gap --kind question --about TokenValidator \
  --question "How are malformed tokens handled?" --claim CLAIM_ID
engram model next                  # prioritized evidence capsule; read-only
engram model resolve GAP_ID --claim CLAIM_ID
engram build . && engram model refresh
engram model review CLAIM_ID --evidence pkg/helper.py:36-43
engram model supersede CLAIM_ID --text "updated explanation" \
  --evidence pkg/helper.py:36-43
engram model retire CLAIM_ID --reason "no longer applicable"
```

Citations support a claim; they do not prove it. Evidence keeps documentation,
extracted, inferred, observed, and ambiguous provenance distinct. Refresh uses
symbol or passage identity: unrelated line insertion only updates locations,
while changed evidence marks linked claims stale and reopens dependent gaps.
Review revalidates a stale claim with current evidence; supersession creates an
atomic replacement; retirement preserves history and reopens dependent resolved
gaps. Review never resolves a gap automatically. Orientation also lists important
unmodeled callable components so an accurate but thin model does not look
complete. `model next` selects an open gap first, then an unmodeled component,
and explains priority, evidence, and next actions. It returns empty only when
both are exhausted and refuses stale selection until refresh.

Unmodeled components are ordered by where understanding has to start, not by
caller count: a program's `main` (C, C++, Go, Rust, Java, Kotlin; the one that
starts the most code first), then each dispatch table (one question per table:
does outside data reach its handlers?), then functions reached only through a
table or callback, then everything else. Own code comes before vendored code
(`deps/`, `vendor/`, `third_party/`), which comes before tests and examples.
Workflows start from the same entry points and follow calls through tables.
Evidence that is only brackets or blank lines is rejected.

Once anything is understood, that flat order is replaced by **next steps**:
only the subjects one step away from what the model already holds — what an
understood function calls, the callbacks it hands over, the table it dispatches
through or names, and (after the table) its handlers. Each next step says which
understood subject it comes from. Steps that lead to code of their own rank
above helpers everybody calls; a call that could land in many places ranks
low. `orient` shows the next steps and only a count of everything else, so the
list stays short and reads room by room.

For a cross-subsystem investigation, `model chain` preserves an ordered
`source → object → transition → primitive → sink` hypothesis. Each step has an
open gap until it is resolved by a current evidence-linked claim; `model
chain-show --id CHAIN_ID` reports missing, stale, and proven steps without
turning connectivity into an exploit claim. Open chain steps receive selection
priority so `model next` continues the same hypothesis instead of jumping to an
unrelated helper. `model chain-list` enumerates their derived proof state.

Unsupported assumptions automatically open linked gaps. MCP exposes the same
lifecycle through `engram_orient`, `engram_model_next`, `engram_model_claim`,
`engram_model_gap`, `engram_model_resolve`, `engram_model_review`,
`engram_model_supersede`, `engram_model_retire`, and `engram_model_refresh`.
Chains use `engram_model_chain`, `engram_model_chain_show`, and
`engram_model_chain_list`.

## Why not graphify?

engram was built as a from-scratch answer to
[graphify](https://github.com/safishamsi/graphify), keeping its best ideas
(provenance discipline, determinism, incremental builds, community detection)
and replacing its weakest layer — retrieval. Measured on graphify's own repo
(~45k LOC), same questions, same 2000-token budget, graphify v0.9.8 in its
zero-LLM AST configuration (see `BENCHMARK.md` for the full method):

| Metric (10 questions with verified ground truth) | graphify | engram |
|---|---|---|
| ground-truth file mentioned | 10/10 | 10/10 |
| ground-truth symbol mentioned | 8/10 | 9/10 |
| **implementation visible in answer** (verbatim `def` line) | **0/5** | **3/5** |
| total query wall-time (10 queries) | 7.7s | 3.3s |
| build time (full) | 8.1s | 4.8s |

The third row is the one that matters for agents: graphify's query output is
node labels and edge lines, so the agent must open files afterwards; engram's
output contains the ranked implementation text itself.

## External benchmark: SWE-bench Lite localization

On 57 real GitHub issues (SWE-bench Lite test split, stratified over all 12
repos, checked out at each issue's base commit): does engram's retrieved
context contain the files the human fix actually edited?

| file-level, n=57 | recall@5 | recall@10 | anyhit@10 | in 2000-tok budget |
|---|---|---|---|---|
| engram | 0.54 | 0.63 | 0.63 | 0.51 |
| BM25 ablation (same index, no graph) | 0.23 | 0.32 | 0.32 | — |

The first run *lost* to the lexical ablation (0.26 vs 0.33 recall@10): doc
and changelog hubs out-ranked source on issue-shaped queries. Two
pre-registered fixes — doc demotion on code-shaped queries, then the anchor
guarantee (a symbol named verbatim in the query gets its definition and
both-direction edges packed) — took recall@10 from 0.26 to 0.63, nearly
2× the lexical baseline. Full method, per-version numbers, and remaining
diagnosed misses: `bench/swe/BENCHMARK-SWE.md`. A companion *comprehension
audit* (can the model recover graph-verified facts through the pack —
none/grep/engram conditions on a contamination-proof corpus) lives in
`bench/comprehension/`: engram 0.98 vs grep 0.56 vs priors 0.20. A
*counterfactual* instrument (`bench/counterfactual/`) mutates real
functions, runs the real suite for causal gold, and asks predictors which
tests will fail: after one `engram observe` run the witnessed tier predicts
the true blast radius at P 0.99 / R 0.99 on fresh gold (2026-10-19, 15
mutants; priors 0.00, grep 0.01) — deterministic predictive test selection
from the provenance graph. Known gap: it over-predicts for best-effort side
effects whose failures are swallowed (see BENCH-COUNTERFACTUAL.md, v9).

Architectural differences:

| | graphify 0.9.8 | engram |
|---|---|---|
| query | lexical trigram/IDF seeds + BFS, depth hardcoded 2 | BM25 + RM3 seeds → local-push personalized PageRank (multi-hop by construction) |
| answer payload | node labels + edges | ranked source passages + edges, budget-packed |
| importance | raw degree | global/personalized PageRank + node specificity |
| store | one indented graph.json, re-parsed per query | SQLite + FTS5, indexed, incremental |
| `import helper; helper.transform()` | unresolved (documented gap) | resolved `EXTRACTED` via per-file import tables |
| C/Solidity | generic parse surface | first-class functions/contracts/macros/modifiers/events/imports |
| docs/papers | need an LLM or agent subagents | deterministic section/link/symbol extraction |
| install | ~30 tree-sitter grammar wheels required | zero deps; one optional wheel |

## The intent layer

Code records *what* the system does. The *why* — intent, traps, hidden
coupling, ownership — is recorded elsewhere, and engram mines it
deterministically (zero LLM) from git history and comments:

- **commit messages** become searchable history chunks; questions containing
  why/when/who/changed automatically boost them (and demote them for plain
  "how does X work" questions)
- **co-change edges**: files that repeatedly change together *with no
  structural edge* — the secret dependency senior engineers warn you about —
  become `co_changes` edges (`INFERRED`, support-scored; a correlation is
  never presented as an extracted fact)
- **trap scores**: fix-density per file (`9 fixes / 16 commits = 0.56`)
  annotates query results, so the model knows which code bites
- **ownership**: top committers per file — "ask Safi about this"
- **cautions**: `HACK`/`FIXME`/`DO NOT`/`INVARIANT` comments become
  first-class caution chunks attached to the enclosing symbol and surfaced
  in every relevant query

`engram why <symbol>` combines all of it with a line-precise `git log -L`
of exactly that symbol's range. Not a git repo? Everything degrades
gracefully to the structural graph.

## The runtime layer

Static analysis guesses; execution knows. `engram observe -- <command>` runs
any Python command (your test suite, a repro script, the app itself) under a
call tracer and merges what actually happened into the graph:

- observed caller→callee pairs become `calls` edges with confidence
  **OBSERVED** — witnessed, not parsed
- static edges that fired get *confirmed*; edges static analysis could not
  see — `getattr` dispatch, registries, callbacks, duck typing — get
  *discovered* (self-hosted run on engram's own 288 tests, 2026-10-19:
  1374 confirmed, **168 discovered**, 1,677,888 calls witnessed)
- call counts land on nodes (`runtime: called Nx in observed runs`) and in
  edge weights, so hot paths are queryable

Python-only (the tracer rides `sys.setprofile` inside the observed process);
other languages keep their static graph.

## The experience layer

A veteran's edge is accumulated, system-specific experience — including lore
that never made it into code or commits. engram gives it a durable home:

```bash
engram note "gateway rejects >9999 — that's why charge() splits" --about charge
engram note "the js frontend is legacy, ignore for new work" --correction
engram feedback useful            # or dead_end / corrected — marks the last query
engram lessons                    # corrections, notes, proven entry points, dead ends
```

Notes attach to the symbol they're about and are retrieved like passages but
labeled NOTE (recorded testimony, not extracted fact). Corrections outrank
every ordinary passage on related questions. Every query is logged
automatically, so `lessons` can show which entry points actually answered
things. Agents get the same powers over MCP (`engram_note`,
`engram_lessons`) — an agent that discovers something the code doesn't say
can write it down for the next session, which is exactly how humans
accumulate tribal knowledge.

## The boundary + the self-audit

A codebase is not understood until its edges to the world are mapped, and
"no blind spots" is only honest if the blind spots are enumerable:

- **external dependencies** become `ext::<package>` nodes (stdlib excluded),
  **environment variables** become `env::<NAME>` nodes wired to the exact
  symbol that reads them, and **entry points** (`__main__` guards, HTTP route
  decorators) are marked — `engram overview` shows all three, so orientation
  starts at the system boundary
- ambiguous call resolution now emits **AMBIGUOUS candidate edges** instead
  of silently dropping — visible uncertainty beats an invisible gap
- **`engram blindspots`** is the map auditing itself: extraction fidelity per
  language (which files got real AST vs the regex floor), opaque files with
  no extractable symbols, cross-file resolution rates with external calls
  accounted separately, % of functions never observed at runtime, whether
  the intent and experience layers are dark. Everything measured, nothing
  estimated — each line is an instruction for making the graph see more.

## How it works

```
scan → extract (per file) → link (cross-file resolve) → SQLite store
     → Louvain communities → report / viz / export / MCP

query: subtoken+stemmed FTS5 BM25 over names and chunk text
     → RM3-style pseudo-relevance expansion from top seed chunks
     → seed weights × node specificity (graph-native IDF)
     → local-push personalized PageRank, edge weights = relation type × confidence
     → passages ranked by α·PPR-rank + β·BM25 (+seed bonus, −test/fixture demotion)
     → token-budgeted context pack with file:line citations
```

**Extraction.** Python gets full stdlib-`ast` fidelity: classes, methods,
imports with alias tables, inheritance, decorators, and *receiver-aware* call
sites (`helper.transform()`, `self.method()`, `v = Cls(); v.method()`). C/C++
models functions, prototypes, structs, macros, includes, declaration↔definition
edges, and conservative function-pointer ambiguity. Solidity models contracts,
interfaces, libraries, functions, modifiers, events, state variables, external
entry points, OpenZeppelin-style imports, and caution chunks for `delegatecall`
and similar sharp edges. Markdown/RST become section trees with path links,
wikilinks, and `inline_code` symbol references. Other languages use tree-sitter
when installed (real AST — strings and comments can't fake calls) or curated
regex as the zero-dependency floor. Configs (JSON/YAML/TOML/INI) contribute
their top-level keys.

**Linking.** Cross-file references resolve conservatively: import-guided call
resolution is `EXTRACTED 1.0`; unique global name match is `INFERRED 0.8`;
2–4 candidates resolve only with directory proximity (`INFERRED 0.6`);
otherwise engram *bails rather than guesses*. Same-named symbols across files
get `similar` edges (the HippoRAG synonym layer) with hub caps.

**Communities.** Pure-Python Louvain (validated at modularity 0.419 on the
Zachary karate club), deterministic ordering, TF-IDF labels, cohesion scores,
and overlap remapping so community IDs and labels stay stable across
incremental rebuilds.

## Tests

```bash
python -m pytest tests/ -q        # 288 tests (2026-10-19); 3 skip without
                                  #   tree-sitter, 6 without git
python bench/regress.py           # no-degradation gate: rebuilds, traces,
                                  #   and asserts every verified floor
                                  #   (anchors, status, observe magnitudes,
                                  #   counterfactual F1 >= 0.95)
```

Covers: extractors (Python receiver-aware cases, C/C++, Solidity), linker
confidence policy, declaration linking, RM3 query expansion, Louvain quality
gates, stable community remapping, push-PPR/cache scale guards, incremental
add/modify/delete, FTS hygiene after deletion, sensitive-file skipping, budget
rendering, all exporters, the MCP server round-trip, and the CLI end-to-end.

## Design notes

See `DESIGN.md` for the full rationale and `BENCHMARK.md` for the
head-to-head method and raw results.
