# Comprehension audit — can an LLM recover verified facts through the context?

Date: 2026-07-07. Subject model: claude haiku via `claude -p`, tools
disabled. Corpus: engram's own repo (written 2026-07-06/07, never
published — the subject model cannot have seen it in training; any correct
answer must come through the provided context).

## Design

Questions are generated mechanically from ground truth (`gen_questions.py`):
graph facts (file_of, callee, caller — EXTRACTED edges only) and AST facts
(param_default, raise_type). Scoring is normalized substring match against
gold alternatives (`run_quiz.py`) — no LLM judge anywhere. 41 questions,
three conditions:

- **none** — question only. Floor: training priors + guessability.
- **grep** — question + one-shot `grep -rn <symbol>` (60 lines). The cheap
  agent baseline.
- **engram** — question + engram's rendered 2000-token pack.

## Methodological incident (kept on purpose)

Run 1 scored none = 0.95 — "priors" recovering facts about an unpublished
codebase. Cause: `claude -p` is an *agent* with read tools enabled by
default, and the harness ran it with cwd inside the repo; under the "none"
condition it simply read the source. Fix: `--disallowedTools` + empty
working directory. Raw leaky rows kept in `quiz_results_leaky.jsonl`.
Lesson for anyone building LLM-judged or LLM-subject benchmarks on agentic
CLIs: **verify the subject's isolation before trusting any condition**, and
keep a never-published corpus in the design — it is what made the leak
detectable at all (0.95 on priors was impossible, so the harness had to be
wrong).

## v1 results (quiz_results_v1.jsonl)

| type | none | grep | engram | n |
|---|---|---|---|---|
| file_of | 0.00 | 0.90 | 0.70 | 10 |
| param_default | 0.20 | 1.00 | 1.00 | 10 |
| callee | 0.20 | 0.10 | 0.60 | 10 |
| caller | 0.40 | 0.30 | 0.40 | 10 |
| raise_type | 0.00 | 0.00 | 1.00 | 1 |
| **overall** | **0.20** | **0.56** | **0.68** | 41 |

Reading:

- The none floor is 0.20, not 0 — caller/callee questions are partially
  guessable (any-of-set scoring; "main" and "query" are good guesses).
  Report deltas over this floor, not absolutes.
- **Complementary strengths.** grep dominates name-anchored locate/read
  questions (the `def` line is a grep hit and carries the path and the
  defaults). engram dominates relational questions (callee 0.60 vs 0.10):
  a call site's *enclosing function* is invisible in grep output but is an
  edge in the graph.
- Every engram miss is an honest UNKNOWN, never a wrong answer — the pack
  lacked the fact. 13 misses: symbol definitions not packed (file_of) and
  caller edges not shown.

## v2 hypothesis (pre-registered before implementation)

If the question names a symbol verbatim that resolves to a graph node, the
pack must contain that node's definition passage and its direct edges in
both directions — the `explain` guarantee folded into `query`. This targets
file_of and caller misses; callee/param questions should be unaffected.
Generic change (any symbol-anchored question benefits), not quiz-specific.

## v2 results (anchor guarantee shipped; none/grep rows unchanged)

| type | none | grep | engram v1 | engram v2 |
|---|---|---|---|---|
| file_of | 0.00 | 0.90 | 0.70 | **1.00** |
| param_default | 0.20 | 1.00 | 1.00 | **1.00** |
| callee | 0.20 | 0.10 | 0.60 | **1.00** |
| caller | 0.40 | 0.30 | 0.40 | **0.90** |
| raise_type | 0.00 | 0.00 | 1.00 | **1.00** |
| **overall** | **0.20** | **0.56** | **0.68** | **0.98** |

Implementation: `_anchor_nodes` (exact-identifier match, ambiguity-capped),
ANCHOR_BONUS on the anchor's code chunk, synthesized definition card for
chunk-less anchors (classes), anchor edges rendered in both directions past
the evidence cap. Regression tests: `tests/test_anchor.py`.

The one remaining miss (caller_27) has module files as gold callers — a
question-generator artifact (module-level call sites), not a retrieval gap.

Post-fix regression check: the SWE-bench localization suite was re-run
after this change (anchors also fire on issue texts) — see
`bench/swe/BENCHMARK-SWE.md` v3 row.

Interpretation limit: the quiz is symbol-anchored by construction, and the
anchor guarantee targets exactly that class — 0.98 means "recorded,
name-addressable facts are reliably deliverable", not "understanding is
solved". The unsolved classes (behavioral/counterfactual questions, facts
requiring composition across passages) need the next instrument.

## Behavioral tier (gen_behavioral.py, behavioral_results.jsonl)

Second instrument, one rung up the ladder: facts written NOWHERE in the
corpus, so no condition can retrieve the answer verbatim.

- **exec_output** (n=12): what does `f(<literal>)` actually return — gold
  obtained by executing the function twice in a subprocess (deterministic
  candidates only). Scored by literal equality (whole answer / first / last
  line; backticks stripped, quotes preserved — two scorer defects found and
  fixed by inspecting misses, all conditions rescored identically).
- **call_path** (n=12): A reaches B through one intermediate — name it.
  Gold = all valid intermediates from BFS over EXTRACTED call edges.

| type | none | grep | engram |
|---|---|---|---|
| call_path | 0.17 | 0.17 | **1.00** |
| exec_output | 0.00 | 0.00 | **0.50** |
| **overall** | 0.08 | 0.08 | **0.75** |

Readings:

- **Multi-hop composition is where the graph is irreplaceable**: grep
  cannot see that A→M→B (call sites don't name their enclosing function;
  no single line contains the path), and scored exactly the guessing floor.
  engram's RELATIONS lines made it 12/12.
- **grep scored 0.00 on mental execution — mechanism, not accident**: grep
  output is isolated matching *lines*, never a full function body, so there
  is nothing to simulate. engram packs whole passages; haiku correctly
  simulated 6/12 implementations it had never seen in training.
- The engram exec misses are informative: two honest UNKNOWNs where the
  function's module-level constants (`_WORD_RE`, `_CAMEL_RE`) were not in
  the pack — a passage is not self-contained if its dependency closure is
  missing. **Pre-registered hypothesis: pack referenced module-level
  constants with anchor passages.** One near-miss (34 vs 32) and three
  verbose wrong answers are genuine simulation limits of the subject model.

### Behavioral v2 — after dependency-closure packing

Module-level `NAME = ...` assignments became `constant` nodes with chunks
(extractor change), and constants referenced by an anchor's passage now
ride along in the pack (`tests/test_closure.py`). Same questions, engram
condition re-run (none/grep untouched; raw v1 rows in
`behavioral_results_v1.jsonl`):

| type | none | grep | engram v1 | engram v2 |
|---|---|---|---|---|
| call_path | 0.17 | 0.17 | 1.00 | 0.92 |
| exec_output | 0.00 | 0.00 | 0.50 | **0.92** |
| **overall** | 0.08 | 0.08 | 0.75 | **0.92** |

Mental execution nearly doubled: with the constants in the pack, the
subject model correctly simulated 11/12 implementations it has never seen
in training — including exact regex/tokenizer behavior. The two remaining
misses: one CLI-call timeout (infrastructure), one wrong intermediate on a
call-path question (answered a plausible sibling; the call_path dip from
1.00 is this single question). SWE-bench localization re-run as v4 after
this change (constants alter graphs corpus-wide) — see BENCHMARK-SWE.md.

## Large-repo replication — django @ ~400k LOC (django_results.jsonl)

Same instrument, 50 questions generated from django's graph at one
SWE-bench base commit (`--src django/**/*.py`), same three conditions,
same subject-model isolation.

| type | none | grep | engram |
|---|---|---|---|
| file_of | 0.20 | 0.90 | 1.00 |
| param_default | 0.00 | 1.00 | 0.80 |
| callee | 0.00 | 0.00 | 1.00 |
| caller | 0.00 | 0.30 | 1.00 |
| raise_type | 0.20 | 0.00 | 1.00 |
| **overall** | **0.08** | **0.44** | **0.96** |

- **Replicates at 65× scale**: 0.96 vs 0.98 on the 6k-LOC corpus.
- **Memorization yields almost nothing**: django is as trained-on as
  Python code gets, yet priors scored 0.08 — commit-specific verifiable
  facts are not in the weights. Familiarity produces confidence, not
  facts (the "prior blindness" effect, measured).
- **grep degrades with scale** (0.56 → 0.44; 60 lines of hits drown in
  400k LOC); the graph's margin widens exactly in the large-repo regime
  the thesis targets.
- 2 engram misses, both param_default honest UNKNOWNs (default not in
  the packed span).
- Latent harness bug found: `engram_context` imported the tool from the
  corpus root — masked while corpus == engram's own repo. Instruments
  must be exercised on a second corpus before their numbers are trusted.

## Caveats

- n=41 on one small (~6k LOC) corpus; the instrument matters more than the
  point estimate. Run on a large repo next (question generator is
  corpus-agnostic given an engram DB).
- raise_type has n=1 (engram's public API rarely raises directly).
- grep condition is one-shot; an iterative grep agent would score higher —
  that comparison belongs to the agent-in-the-loop A/B, not here.
- Substring scoring is generous to verbose answers; UNKNOWN-vs-wrong
  asymmetry is not yet scored (a wrong confident answer is worse than
  UNKNOWN — future: penalize confident errors separately).
