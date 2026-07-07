# engram vs graphify — head-to-head method and results

Date: 2026-07-06. Machine: Linux 6.17, Python 3.12.3.
graphify: `graphifyy 0.9.8` (installed via uv tool), zero-LLM AST configuration
(`graphify update . --no-cluster`) — the same configuration graphify's own
BENCHMARKS.md uses for graph construction ("Graphs build AST-only with no
LLM"). engram: v0.1.0, zero-dependency floor (no tree-sitter), default build.

## Corpus

graphify's own repository (github.com/safishamsi/graphify @ 2026-07-07,
~45k LOC Python + docs + fixtures). Chosen deliberately as *home turf for
graphify*: its extractors were tuned on this code, and the corpus contains
its own tests and evaluation fixtures.

- graphify build: 10,618 nodes / 19,121 edges, 8.1 s, 8.8 MB graph.json
- engram build: 7,564 nodes / 14,729 edges / 8,284 text chunks, 4.8 s, 29 MB
  SQLite (includes full passage text; graphify stores no passage text)

## Questions

10 questions, each with a ground truth (file, symbol) verified by grep before
running either tool (see `head2head.py`). Both tools got identical questions
and `--budget 2000`. Scoring is substring presence in stdout — favors neither
tool's output format.

## Results

| metric | graphify | engram |
|---|---|---|
| ground-truth file mentioned | 10/10 | 10/10 |
| ground-truth symbol mentioned | 8/10 | 9/10 |
| wall time, 10 queries | 7.7 s | 3.3 s |

Evidence recall (round 2, 5 questions): does the output contain the actual
`def <ground-truth-symbol>` line, i.e. can an agent answer without a follow-up
file read?

| | graphify | engram |
|---|---|---|
| implementation visible in answer | 0/5 | 3/5 |

graphify scores 0/5 by design — its query output contains node labels and
edge lines only, never source text. engram's two misses (`_split_community`,
`check_semantic_cache`) are budget-bound: both are correctly seeded and both
appear at `--budget 6000`; at 2000 tokens they lose the passage cutoff to
higher-ranked chunks.

## Honest caveats

- n=10/n=5 is a smoke benchmark, not LOCOMO. It measures code-QA retrieval on
  one repo. graphify's published LOCOMO/LongMemEval numbers use a separate
  benchmark harness (with a local embedder) that is not part of the shipped
  `graphify query` path being compared here.
- The mention-recall metric saturates (both tools 10/10 on files) because
  both seed correctly on lexical matches; the differentiating metrics are
  evidence recall and latency.
- engram's retrieval was improved twice *during* this benchmark (porter
  stemming, fixture demotion, rank normalization — all generic, none
  question-specific). The final numbers are from a clean rebuild + rerun.
  Risk of overfitting to this question set is real; treat the deltas as
  directional until replicated on another corpus.
- Disk: engram's DB is 3.3× larger because it stores passage text — that is
  the feature being measured in evidence recall.

## Reproduce

```bash
git clone https://github.com/safishamsi/graphify graphify-repo
cd graphify-repo
graphify update . --no-cluster          # graphify graph (zero-LLM AST config)
engram build .                          # engram graph
python head2head.py                     # scripts in this repo's bench/ dir
python head2head2.py
```
