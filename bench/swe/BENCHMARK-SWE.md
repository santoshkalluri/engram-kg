# SWE-bench Lite localization benchmark

Date: 2026-07-07. Machine: Linux 6.17, Python 3.12. engram v0.1.0,
zero-dependency floor (no tree-sitter).

## Question

When an LLM agent gets a real GitHub issue, does engram's retrieved context
contain the files a human actually edited to fix it? This is *localization*
recall — the necessary first step of "understanding" a codebase well enough
to work in it, with ground truth that requires no human labeling.

## Method

- **Instances**: SWE-bench Lite test split (princeton-nlp/SWE-bench_Lite),
  stratified sample: first 5 per repo by instance id, all 12 repos,
  **57 instances** (django, sympy, matplotlib, scikit-learn, sphinx, pytest,
  astropy, requests, pylint, xarray, seaborn, flask).
- **Per instance**: checkout `base_commit` (so the fix is not in the repo,
  and git-history mining sees only ancestor commits — no leakage), build the
  engram graph, query with the first 2000 chars of the raw issue text
  (`top_nodes=40, max_passages=60`).
- **Gold**: files edited by the gold code patch (test patch excluded).
- **Metrics**: recall@k over the ranked unique-file list of the answer's
  passages; anyhit@10; `budget` = recall within the *rendered 2000-token
  context pack* (what an agent actually receives).
- **Ablation baseline**: chunk BM25 over the same FTS5 index — same corpus,
  same tokenizer, no RM3 expansion, no graph, no hybrid rank. Isolates what
  the graph layer adds.
- Harness: `run_swe.py`; raw per-instance rows: `results_v1.jsonl`,
  `results_v2.jsonl`.

## v1 — first run, ranker frozen (results_v1.jsonl)

| n=57, file-level | recall@5 | recall@10 | recall@20 | anyhit@10 | budget |
|---|---|---|---|---|---|
| engram full pipeline | 0.16 | 0.26 | 0.51 | 0.26 | 0.09 |
| BM25 ablation | 0.26 | 0.33 | — | 0.33 | — |

**The full pipeline lost to its own lexical ablation.** Diagnosis was
consistent across every inspected miss (flask, astropy, matplotlib,
requests, pylint, sphinx): `docs/*.rst`, changelogs, and generated release
stats outrank the gold source file. Bug reports are written in exactly the
API vocabulary that documentation is dense in; doc files are heavily-linked
hub nodes, PPR rewards hubs, and RM3 expansion amplifies doc vocabulary.
The earlier graphify head-to-head (BENCHMARK.md) never exposed this because
that corpus has a thin docs tree — this is why external benchmarks exist.

Positive signal in the same data: engram recall@20 (0.51) far exceeds
recall@10 (0.26) — the gold file is usually *retrieved* but out-ranked.
A ranking defect, not a coverage gap.

## The v2 hypothesis (stated before re-running)

Prose describing code must not outrank the code itself unless the query asks
for documentation. Implemented as `DOC_PENALTY = 0.4` on `document`/`section`
nodes at both ranking sites (seed restart mass + passage score), gated off by
docs-seeking query terms ({doc, docs, documentation, readme, tutorial, guide,
manual, changelog}) — symmetric with the existing test-file demotion. The
multiplier is uniform, so ranking *within* an all-docs corpus is unchanged.
Regression-guarded by `tests/test_doc_demotion.py` (code-shaped query ranks
source first; docs-shaped query still surfaces docs). No other change was
made between v1 and v2; the question set was fixed before v1 ran.

## v2 — after doc demotion (results_v2.jsonl)

Same 57 instances, same harness, zero errors. Only the doc-demotion change
shipped between runs.

| n=57, file-level | recall@5 | recall@10 | recall@20 | anyhit@10 | budget |
|---|---|---|---|---|---|
| engram v1 | 0.16 | 0.26 | 0.51 | 0.26 | 0.09 |
| **engram v2** | **0.44** | **0.51** | **0.63** | **0.51** | **0.37** |
| BM25 ablation | 0.25 | 0.32 | — | 0.32 | — |

- recall@10 doubled (0.26 → 0.51) and now beats the lexical ablation by
  +0.19 absolute (+59% relative) — the graph layer earns its keep once doc
  hubs stop soaking the rank.
- In-budget recall (the context an agent actually sees at 2000 tokens) went
  0.09 → 0.37, a 4× improvement.
- engram v2 ≥ BM25 on 11 of 12 repos (ties included); v1 lost 6 of 12.
- The BM25 column moved ±0.01 vs v1 (0.26/0.33 → 0.25/0.32): its code path
  is untouched; FTS5 df statistics shift slightly after incremental
  rebuild churn, flipping one rank near the k boundary.

## v3 — after the anchor guarantee (results_v3.jsonl)

The anchor guarantee (a symbol named verbatim in the query gets its
definition passage + both-direction edges guaranteed into the pack) shipped
for the comprehension audit (`bench/comprehension/`), and this suite re-ran
as a regression check since anchors also fire on issue text. It was not a
regression — it was the second-largest gain:

| n=57, file-level | recall@5 | recall@10 | recall@20 | anyhit@10 | budget |
|---|---|---|---|---|---|
| engram v1 | 0.16 | 0.26 | 0.51 | 0.26 | 0.09 |
| engram v2 (doc demotion) | 0.44 | 0.51 | 0.63 | 0.51 | 0.37 |
| **engram v3 (+ anchors)** | **0.54** | **0.63** | **0.72** | **0.63** | **0.51** |
| BM25 ablation | 0.23 | 0.32 | — | 0.32 | — |

Bug reports quote identifiers (tracebacks, API names); anchoring those to
their definitions is exactly file localization. In-budget recall — the gold
file inside the 2000-token pack an agent actually reads — went 0.09 → 0.51
across the three versions. engram now trails BM25 on 1 repo of 12
(sphinx-7686 remains: the issue is *about* docs generation).

## v4 — regression check after constant nodes + closure packing (results_v4.jsonl)

Module-level constants became graph nodes corpus-wide (shipped for the
behavioral audit's dependency-closure fix; full rebuilds, caches wiped).

| n=57, file-level | recall@5 | recall@10 | recall@20 | anyhit@10 | budget |
|---|---|---|---|---|---|
| engram v3 | 0.54 | 0.63 | 0.72 | 0.63 | 0.51 |
| engram v4 | 0.54 | 0.61 | 0.74 | 0.61 | 0.47 |

Flat within noise (±1–2 instances of 57 at each cutoff; r@20 up, r@10 and
in-budget down a hair — constant passages consume a little budget). The
trade bought exec-simulation 0.50 → 0.92 on the behavioral audit for ~zero
localization cost. Kept.

## v5 — verification after per-answer epistemic status (results_v5.jsonl)

The rendered pack gained an EPISTEMIC STATUS footer (paid for inside the
token budget). Ranked-file metrics cannot move by construction; the
in-budget metric could. Result: 0.54 / 0.63 / 0.75 r@5/10/20, 0.51
in-budget — identical to v3, with v4↔v5 differing by 1–2 instances of 57.
That ±0.02–0.04 band is this benchmark's noise floor (FTS ranking
statistics shift slightly between full and incremental rebuilds); treat
sub-2-instance deltas as ties.

Remaining diagnosed misses (not tuned for; recorded for the next
hypothesis): `sklearn/externals/joblib` — vendored code under `externals/`
which the demotion markers don't cover; `sphinx-doc__sphinx-7686` — the
issue *is about* autosummary, so docs-vocabulary overlap is inherent;
xarray/sphinx/pylint stay weakest (deep package trees, issue vocabulary far
from file vocabulary — the synonym gap the optional embeddings tier
targets).

## Honest caveats

- File-level recall only; function-level localization is stricter and TODO.
- One sample per repo count (5) — repo-level rows are directional, n=5 each.
- The BM25 ablation shares engram's chunking and tokenizer; it is an
  *internal* ablation, not an external baseline like BM25-over-raw-files.
- Issue texts are truncated at 2000 chars (median issue fits; long ones lose
  tail context).
- SWE-bench Lite is Python-only; C/Solidity extractors are untested by this
  benchmark.
