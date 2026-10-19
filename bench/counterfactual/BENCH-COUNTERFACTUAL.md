# Counterfactual blast-radius prediction — can consequences of a change be
# predicted without executing it?

Date: 2026-07-07. Corpus: engram's own repo (never published — priors
cannot help). Subject model: claude haiku, tools disabled, empty cwd.

## The problem (open, to our knowledge unmeasured)

Given "function X breaks", predict exactly which tests fail — *before
running anything*. This is level-4 understanding (modify): it requires
composing reachability across the whole system, and the ground truth is
causal, not textual — no passage anywhere states the answer.

## Method

`gen_mutations.py`: poison mutation (function's first statement becomes
`raise`), run the real suite, record exactly which tests fail, restore.
A test fails iff it dynamically reaches the function, so gold = the true
blast radius, measured. 14 mutations with non-empty gold (1–21 failing
tests each; suite green at baseline; uncovered mutants discarded).

`run_predict.py`: four predictors of the failing-test set —
`none` (priors), `grep` (function-name hits, 60 lines), `engram`
(haiku + `engram impact` depth-4 closure), `static` (the impact closure's
test entries themselves, NO model). Scored as set precision/recall/F1
against gold. Subject isolation as in BENCH-COMPREHENSION.md.

## Results

v1 = structural graph only. v2 = after one traced run of the suite
(`engram observe -- pytest`: 325,955 calls witnessed, 309 static edges
confirmed, **193 dynamic-dispatch edges discovered** that static analysis
had bailed on — `self.graph.method(...)` attribute dispatch).

| predictor | v1 P / R / F1 | v2 P / R / F1 |
|---|---|---|
| none (priors) | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 |
| grep | 0.07 / 0.07 / 0.07 | 0.01 / 0.00 / 0.01 |
| engram (LLM + impact) | 0.39 / 0.40 / 0.33 | 0.54 / 0.60 / 0.53 |
| static impact closure | 0.36 / 0.46 / 0.33 | **0.50 / 0.85 / 0.57** |

## Findings

1. **Blast-radius prediction without execution is achievable — from
   structure, not priors.** 0.85 recall of actually-failing tests, on a
   codebase the model has never seen, where priors score zero and grep 
   scores ~zero (tests rarely name the internals they transitively reach).
2. **The runtime layer is what closes the gap, and this measures its value
   causally for the first time**: recall 0.46 → 0.85 comes almost entirely
   from the 193 witnessed dynamic-dispatch edges. v1's total misses
   (`neighbors`, `_finish_adjacency`, `global_pagerank` — 0.00 despite
   16–21 gold tests) all went through attribute dispatch that the static
   resolver correctly refused to guess; `global_pagerank` went 0.00 → 1.00.
3. **The LLM adds nothing over the closure itself** (0.53 vs 0.57 F1 — it
   prunes true positives). Consistent with every result today: the
   capability lives in the delivered context; the model is the reader,
   not the knower.
4. **Not circular, amortized**: gold was generated before the traced run,
   and the trace observed a *green* suite (reachability, not failures).
   One traced run buys blast-radius prediction for every function — this
   is deterministic *predictive test selection* (an industry problem
   usually attacked with learned models) falling out of the provenance
   graph for free: "which tests should I run for this change" answered at
   0.85 recall with zero ML.

## v3/v4 — the witnessed tier (test attribution)

The tracer now credits every call to the pytest test running it
(`PYTEST_CURRENT_TEST`; attribution is transitive by construction), giving
`exercises` OBSERVED edges: test → function it was seen executing. One
traced green run produced 5,460 of them. `engram impact` reports this as
its witnessed tier; the static predictor uses it when present.

v3 exposed a bench defect (fuzzy `_best_node` resolved
`stabilize_communities` to the wrong node — impact now resolves exact
key/name deterministically first), and v4 rescored:

| static predictor | precision | recall | F1 |
|---|---|---|---|
| v2 (call closure, depth 4) | 0.50 | 0.85 | 0.57 |
| **v4 (witnessed tier, exact resolution)** | 0.55 | **0.95** | 0.62 |

Six of 14 mutations at P=1.0. The residual precision loss has ONE root
cause, verified by reading the call paths: tests that *reach* the mutant
through `except Exception: pass` guards (`log_query`,
`_record_query_ms`) execute it but survive its failure. Reaching ≠
failing when the path is shielded.

## v5 — guard-aware failure tier (effects layer v0)

Call sites lexically inside `try:` bodies now mark their edges
`guarded` (extractor + schema v4; handlers/else/finally correctly
unguarded — `tests/test_guarded.py`). Impact splits witnessed tests into
"unguarded path — fail if it breaks" vs "shielded"; the static predictor
uses the will-fail tier.

| static predictor | precision | recall | F1 |
|---|---|---|---|
| v2 (call closure) | 0.50 | 0.85 | 0.57 |
| v4 (witnessed tier) | 0.55 | 0.95 | 0.62 |
| **v5 (guard-aware)** | **0.75** | 0.94 | **0.79** |

7 of 14 mutations at P=1.0. The four remaining low-precision rows
(`node_id`, `get_meta`, `_finish_adjacency`, `_record_load_meta`) share
one diagnosed cause: **failure propagation is path-specific** — a test can
sit in the unguarded *static* closure through a route it never executes
dynamically, while its *actual* route is guarded. Next (pre-registered,
v6): per-test path attribution — the tracer records which caller→callee
edges each test traversed, and propagation walks only witnessed-for-that-
test unguarded edges. That closes the remaining ~0.2 precision or finds
the next real thing.

## v6/v7 — per-test paths, fresh gold, and the stdlib-gap bridge

v6 (per-test path attribution) scored identically to v5 — and diagnosing
that flatness exposed **gold staleness**: the mutation gold had been
measured six code-changes earlier; new call paths (anchors, status,
closure) had since changed which tests reach what. Lesson for the
instrument: *causal gold and graph must come from the same code state* —
gold is regenerated with the harness now (`mutations_stale.json` kept).

On fresh gold, per-test paths ≈ node-level closure (honest negative:
static-path-vs-dynamic-path divergence is rare in this corpus, though the
fixture proves the mechanism — `tests/test_guarded.py::test_conditional`).
The real remaining failure was `visit_Call` at 0.00: functions reached
through *stdlib dispatch* (ast.NodeVisitor) had no in-root caller, so
attribution and path chains broke. Fix: attribution needs only the callee
in root, and traced paths bridge out-of-root frames to the nearest in-root
ancestor (path data only — never synthesized into `calls` facts).

| static predictor (fresh gold, n=14) | precision | recall | F1 |
|---|---|---|---|
| node-level guard closure (v5 rule) | 0.71 | 0.85 | 0.75 |
| **v7: bridged per-test paths** | **0.77** | **0.91** | **0.81** |

`visit_Call`: 0.00 → 0.82/0.93 — 57 tests witness it, the bridge connects
the chain, and the pipeline's per-file extraction guard correctly shields
the ~40 build-path tests while the 15 direct extractor tests stay in the
will-fail tier. Remaining weak rows (`get_meta`/`set_meta`, P≈0.3): ~36
witnessed unguarded-looking paths that survive the poison — next
diagnosis; suspects are non-lexical guards (`contextlib.suppress`,
conditional handling) the guard flag can't see yet.

SWE localization re-ran flat (0.63 r@10) after the guard-flag extraction
change — results_v6.jsonl.

## v8 — error-aware gold and the two channels of failure (endgame)

Diagnosing the stubborn `get_meta`/`set_meta` precision exposed the last
defect — in the GOLD, not the predictor: pytest reports fixture/setup
crashes as `ERROR`, not `FAILED`, and the harness only counted FAILED.
Poisoning `set_meta` really breaks **66** tests (17 failed + 49 errored);
the gold said 17. The predictor had been penalized for being right.
Gold regenerated counting both (`mutations_failonly.json` kept).

On error-aware gold the picture inverted and clarified:

| predictor | precision | recall | F1 | predicts |
|---|---|---|---|---|
| guard-filtered witnessed paths | **1.00** | 0.63 | 0.71 | tests that fail with an exception **at the fault** |
| **plain witnessed set** | **1.00** | **0.99** | **0.99** | tests that **break at all** |

**Failure propagates through two channels.** Control flow: the exception
climbs the stack until a guard catches it — the guard/path machinery
models this exactly (precision 1.00). Data flow: a guard that swallows
the exception leaves degraded state behind (a build that "succeeded"
with an impoverished graph), and the test breaks downstream anyway —
shielded from the exception ≠ shielded from failure. The witnessed set
captures both channels; the guard filter isolates the first. They are
answers to different questions, and `engram impact` reports both tiers.

## The result

Predicting the consequences of a change without executing it — the
problem priors score 0.00 and grep 0.01 on — is **solved for traced code
on this corpus: P 1.00 / R 0.99**, deterministically, from ONE traced
green run, zero ML. The arc ran F1 0.33 → 0.99 across eight versions,
every step forced by a diagnosed failure: dynamic dispatch (runtime
witnessing), wrong-node resolution (exact match), missing attribution
(exercises edges), exception semantics (guard flags), stdlib-dispatch
gaps (path bridging), stale gold, and finally the gold's own blindness
to fixture errors. Three of the eight defects were in the *measurement*,
not the system — instruments need the same adversarial iteration as the
thing they measure.

Scope honesty: poison mutations probe reachability-level breakage — the
witnessed set is exactly calibrated for that. Subtler operators (wrong
value, off-by-one) weaken the data channel and will pull the useful
signal back toward the guard/path tiers; that is the designed next
extension, plus replication on an external repo.

## Subtle operators — the two-channel theory tested where the fault whispers

`gen_subtle.py`: three non-raising operators (negate first condition,
off-by-one in first integer comparison, return-None), one per mutant,
error-aware gold, 12 mutants. Pre-registered prediction: witnessed recall
stays ~1.0 (a test cannot fail from code it never executes), witnessed
precision collapses to the fraction of executing tests that actually
assert on the behavior.

| predictor | poison gold | subtle gold |
|---|---|---|
| witnessed set | P 1.00 / R 0.99 | P 0.40 / **R 0.92** |
| guard-filtered paths | P 1.00 / R 0.63 | P 0.47 / R 0.84 |

Per operator (witnessed): negate P 0.43, retnone P 0.54, **offbyone
P 0.03** — of the tests that execute an off-by-one boundary, ~one in
thirty notices. Subtle blast radii are also inherently tiny (1–4 tests
vs 16–66 for poison; `_migrate` negate at 66 is the exception).

**Conclusion:** the theory held. Reachability (witnessed) is necessary
and nearly sufficient for screaming faults; for whispering faults it is
necessary and wildly insufficient — the missing knowledge is *assertion
sensitivity*: which tests check which values. That layer does not exist
in any current graph tier, its absence is now measured (precision gap
1.00 → 0.40, worst-case 0.03), and it is the designed next extension
(candidate sources: assertion AST analysis per test, or per-test traced
values). Also measured for free: the suite's own mutation-detection
weakness — most subtle mutants tried were discarded because NO test
noticed them.

## The LLM back in the loop (predict_results_llm_v1/v2/results.jsonl)

Drift check: the instrument had evolved into graph-only scoring. Re-ran
the subject model (haiku, isolated) with the v8-quality impact context on
fresh error-aware gold:

| condition | P | R | F1 |
|---|---|---|---|
| priors / grep | 0.00 | 0.00 | 0.00 |
| labels only, "list up to 15" prompt | 0.85 | 0.52 | 0.53 |
| + shielded-is-not-safe lesson verbalized | 0.87 | 0.54 | 0.56 |
| **+ answer-length cap removed** | **0.87** | **0.92** | **0.87** |
| graph oracle ceiling | 1.00 | 0.99 | 0.99 |

Decomposition of the model-vs-oracle gap: the stale 15-item prompt cap
(instrument defect #4 — gold grew to 66 after error-aware counting) cost
0.31 F1; the verbalized data-channel lesson contributes on top of it;
the true model residual is 0.12. The full loop is demonstrated: the
system *discovers* a causal truth (shielded ≠ safe), *verbalizes* it into
the pack, and the reader model *acts* on it — 0.53 → 0.87 end to end,
against baselines at zero. Remaining known miss: `extract` is an
ambiguous name across extractors, and the bench passes the bare function
name to impact — pass the full node key instead (harness improvement,
queued).

## What "solved" looks like now

- **As test selection, solved for traced code**: "which tests must re-run
  after changing X" is answered deterministically at 0.95 recall (misses
  are suite-drift between gold generation and the traced run). This is
  the industrially useful form of the problem, from one traced run,
  zero ML.
- **As failure prediction, one semantic feature short**: a static
  called-under-try flag per call site (effects layer v0,
  pre-registered) would split the witnessed tier into "will fail" vs
  "executes but shielded" — the 8 low-precision rows all fall in the
  second bucket via the same two guard sites.
- Priors and grep remain ≈0 throughout: none of this is recoverable from
  familiarity or lexical search.

## Caveats

- n=14 mutations, one ~6k-LOC repo, one mutation operator (poison/raise).
  A demonstration of feasibility and of the runtime layer's causal value —
  not a solved problem. Replication on a larger external repo is next.
- Precision 0.50 means the depth-4 closure over-predicts (reachable ≠
  failing when calls are guarded/mocked); depth tuning and OBSERVED-edge
  weighting should trade R for P.
- Poison mutations measure reachability blast radius; subtler mutations
  (wrong value, off-by-one) have smaller true radii and are harder —
  the instrument generalizes, scores will drop.

## v9 — 2026-10-19: stale gold again, a fifth instrument defect, and a third failure pattern

**Trigger.** `bench/regress.py` failed its floor: witnessed F1 0.937 on the
2026-10-01 gold (14 mutants). Per-mutant scoring showed it was staleness,
not a regression. Recall held at 0.991. Precision fell to 0.896 because the
gold predated 46 new tests (`test_c_dispatch_gaps.py`, the new
`test_registry.py` tests): the five foundational mutants (`insert_nodes`,
`get_meta`, `set_meta`, `upsert_file`, `stabilize_communities`) dropped to
P 0.77, and `_dependents` to P 0.74. The two recall misses were a renamed
hook test and `test_cli_end_to_end` (a subprocess; see the end of this
section). The gold was kept as `mutations_prev_2026-10-19.json`.

Note: that gold had mutants with 153–154 failing tests, yet
`gen_mutations.py` discards anything above 70. So it was not produced by
the committed script as-is.

**Instrument defect #5: parametrized test ids.** Regenerating at 17a9513
gave F1 0.865. Two rows were wrong in the *gold*. pytest reports
`FAILED tests/test_ledger.py::test_read_parser[cat x.c-expected0]`, and the
`(\S+)` capture cut it at the first space, giving `...test_read_parser[cat`.
The tracer keys tests as `tests/test_ledger.py::test_read_parser` (params
dropped, `::Cls::m` becomes `::Cls.m`; `observe._test_node_key`). No
prediction could ever match the truncated id: `_strip_wrappers` scored 0.00,
`_copy_key` 0.83. The suite now has 29 parametrized instances in 3 tests.
Fix: the harness now emits gold in the tracer's key space. Collection errors
(no `::`) give no id, so such a run is discarded rather than turned into
gold. Raw-id run: `gen_2026-10-19_17a9513_rawids.log`.

**Fresh, normalized gold at 17a9513** (`mutations_17a9513.json`; 15
mutants, gold 1–58 tests, 192 total):

| predictor | P | R | F1 |
|---|---|---|---|
| plain witnessed set (the gated tier) | 0.878 | **1.000** | 0.887 |
| guard-filtered will-fail tier | 0.933 | 0.708 | 0.734 |

13 of 15 rows are at F1 1.00. The gate fails on two rows, both precision:

- `registry._save`: gold 17, witnessed 196 (P 0.09).
- `hook._strip_wrappers`: gold 1, witnessed 13 (P 0.08).

**Cause: fault-isolated best-effort side effects (a third pattern).**
Every build ends with `registry.register(db)`, which is documented "Never
raises: a build must not fail over this" (`except Exception: pass`). Its
call to `_save` is the only guarded caller. A poisoned `_save` is
swallowed in all 196 witnessed tests. Only the tests that then *read the
registry* fail. Hook processing behaves the same way: `_record_reads` runs
inside `except Exception` (`hook.py:646` at 17a9513, `:684` at ecb942e), so 12 of the 13 tests that
execute `_strip_wrappers` survive.

v8 said "shielded is not safe": a swallowed failure leaves degraded state
that downstream code consumes. That held for the build pipeline. Here,
shielded *is* safe for 179 of 196 tests, because nothing they assert on
consumes the swallowed effect. Neither tier models this:

- The witnessed set counts every reacher (P 0.09).
- The guard tier gets P 1.00 but R 0.59. It drops the 7 data-channel
  failures, e.g. `test_build_registers_the_map`: register swallows the
  error, then the test reads the empty registry.

The missing knowledge is *which tests consume the swallowed effect*.

A second, smaller defect sits in the predictor's guard flag: it is
exception-type-blind. `_strip_wrappers`' only caller,
`reads()` (`hook.py:577` at 17a9513, `:615` at ecb942e), is inside `try: ... except ValueError`. The edge
is marked guarded, but `RuntimeError` passes straight through. The one
real failure (`test_read_parser`, which calls `reads()` directly) is
therefore classed as shielded, and the guard tier scores 0.00 on that row.

Neither was fixed here (`engram/` was out of scope for this pass).

**HEAD moved during the run.** `ecb942e` added 20 tests
(`tests/test_trust.py`). The 17a9513 gold scored 0.809 on the `ecb942e`
graph, from the same new-test staleness. The gold was regenerated at
`ecb942e` (`mutations.json`, `gen_2026-10-19.log`). The changed candidate
list made seed 23 draw 15 *different* functions (gold 2–54, 181 total):

| predictor (ecb942e, n=15) | P | R | F1 |
|---|---|---|---|
| **plain witnessed set** | **0.992** | **0.988** | **0.989** |
| guard-filtered will-fail tier | 0.667 | 0.457 | 0.497 |

The gate passes: F1 0.989, floor 0.95 unchanged.

**The pass comes from the sample, not a fix.** Poisoning the two
weak functions directly at `ecb942e` (`mutations_shielded_ecb942e.json`,
same `poison`/`failing_tests` code) gives:

- `_save`: gold 33, witnessed 214, F1 0.259.
- `_strip_wrappers`: gold 1, witnessed 19, F1 0.100.

The weakness is still there. With 15 random mutants, whether the gate sees
it is luck: two shielded-safe rows in a sample pull the mean below 0.95.
These targeted rows are recorded, but they are *not* in the gated gold.
Whether to pin them there is a gate-design decision, not made here.

Remaining recall misses are one known blind spot: the tracer is
in-process, so calls in a subprocess are never witnessed:

- `registry.check`: 2 of 11 tests, through its detached
  `subprocess.Popen` background check (`registry.py:334`).
- `test_cli_end_to_end`: runs `python -m engram` as a subprocess.

**Next (pre-registered):**

1. An exception-type-aware guard flag. A `try` only shields
   `RuntimeError` if a handler is bare, `Exception` or `BaseException`.
2. An effect-consumer signal. A guarded call is safe for a test only if
   that test never witnesses a read of what the swallowed callee writes.
   Example: registry `load` for `_save`.
3. A decision on whether the gate should carry fixed hard rows next to
   the random sample.

## v10 — fresh gold at 95eecfc: the sample drew two shielded functions

Gold regenerated against `95eecfc` (notes durability, read-only opens,
tree-sitter receivers, C members; suite 325 tests) in a clean clone;
previous gold kept as `mutations_ecb942e.json`. Gate result: **F1 0.904,
FAIL**. Per mutant, 13 of 15 score 1.00 (one at 0.98). The two below the
floor are `registry.load` and `registry._path`: gold 42, witnessed 241,
P 0.17 / R 0.98 each. Same cause as v9: `registry.register` runs on every
build inside `except Exception: pass`, so 241 tests execute these functions
and only the 42 that read the registry afterwards fail. `engram impact
registry.load` itself reports 215 of 231 witnessing tests as shielded.

This is not a regression — the predictor is unchanged and the 13 ordinary
rows are perfect — but it is the third time the random sample decided
pass/fail. The gate needs a decision (not taken here): gate the witnessed
set on RECALL (what it promises: a test cannot fail from code it never
ran) and the guard-aware tier on PRECISION, or pin fixed rows beside the
sample. The floor is left at 0.95 and the gate is left red on purpose.
