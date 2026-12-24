# engram reference

Every feature in detail. New here? Start with the [README](../README.md).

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

## Check queue: one rule, one check per place that could break it

An agent that states a rule tests it on two or three places and moves on. The
place that breaks the rule is the one it did not open. Here the map does the
listing:

```bash
# a rule every caller must keep -> one check per call site
engram check assume --about buf_copy --text "len is never larger than dst"
# a rule about Solidity state -> one check per function that writes any of them
engram check invariant --about totalShares --about balances \
  --text "totalShares equals the sum of all balances"

engram check next                  # the most important open check, with its source
engram check resolve CHECK_ID --verdict holds|violated|unclear \
  --note "why" --evidence drv/b.c:7
engram check list [--rule CLAIM_ID] [--status open]
```

`assume` opens one check per call site: every line, in every function, that
uses the subject (a function that calls it five times is five questions). It
follows prototypes, macros that expand to it at any depth (also a same-named
macro stub and `#define alias subject`), calls through an ops table or
interface slot, and lines that store the function in a table or hand it out as
a callback (the table line is listed even when the code that calls through the
slot is: the map can file an entry under the wrong field). A constructor's call
sites are the lines that spell its class (`new Token(x)`, `Token{salt: s}(x)`,
`is Token(5)`, `Vault(...)`), also where the class is handed on as a value
(`defaultdict(Vault)`, `K = Vault`, `type(Token).creationCode`) or re-exported
under another name by a package. Then it searches the text: every other line of
mapped code that spells the name, also under an import alias (`import {f as
g}`), and has no link in the map gets its own check (a pointer kept in a
variable, a call inside a function the parser could not see, a method reached
through an untyped receiver, a recursive call, a call the map tied to an
overload). A line is left out only when it cannot be the subject: a comment, a
string, an import, the prototype; in C a struct field or a declared variable of
that name, a file that always has its own static function of that name (not one
that exists only under `#if`), another file when the subject is static; in
Solidity a bare name in a contract that does not inherit the subject's
contract, and `x.f()` when the subject is a modifier or an internal function; a
file in another language. Every line ruled out this way is counted and shown
with its reason in `check list`, never dropped silently. More than 200 such lines become one check that can never
hold (`--text-limit N` opens more). Every file of the tree that is not mapped
source code (`entry.S`, `gen.inc`, an ignored or generated path, an oversized
file, configuration) is searched as plain text and gets a check per file that
spells the name; documents share one. An entry point gets an "any outside
caller" check; a Solidity function bound to an operator and a Python protocol
method (`__getitem__`, `__call__`, ...) get a check saying their implicit uses
are not listed; a function nothing calls or names gets a "find what runs it"
check instead of a silent pass, and it says so when lines were ruled out.

`invariant` lists every writer of the named state variables: direct writes
(`v[k] += x`, `v.f = x`, `delete v`, `v.push`, tuple assignment, `sstore`,
`bytes(v)[0] = x`), writes through a storage pointer or a reference a function
returns (`_pos(k).debt = x`, `positions.get(a).update(2)`), library calls and
by-reference passes on the variable, `Base.v = x`, writes in modifiers (with or
without a parameter list) and in the old unnamed fallback, and writes to a base
contract's variable from another file (when two contracts carry the base's name
and the imports do not decide, each is linked, marked as a guess). Code that
does `delegatecall` / `sstore`, or reaches such code within eight calls, is
listed for every contract that shares the storage: the declaring contract,
everything derived from it, and everything those inherit. One last check asks
for what no map can list (proxies, upgrades, contracts outside the map). `view`
and `pure` code is never a writer.

A verdict needs the check's own line to have been shown (the default view; a
long function is shown as windows, `engram check show ID --lines A-B` shows
more), a note that is a sentence, and for `holds` / `violated` a citation that
lies inside the shown function, is code and not a comment, and is on lines that
were shown. A check with no call site of its own shows the subject and takes
its evidence there; a check on a file outside the map shows its uses and takes
evidence on lines of that file that were shown. `engram ledger seen` does not
count as shown.
`violated` opens a `conflict` gap, so `model next` brings the hypothesis up,
and cannot be changed to `holds` while that hypothesis is open. `unclear` stays
on the list, after the open ones.

A verdict is about more than the checked lines, and it dies with any of them:
the function (with its decorators; in Python with its indentation); the
functions, macros (whole, and what a macro calls), constants and state
variables its code calls or names, one step away, including the definition
behind a prototype, every implementation behind a slot or interface it calls
through, callees and Python attributes the map could not link when at most six
functions carry that name, and the code that sets an immutable; the type, enum
and layout definitions that share a name with any of that, in its file and in
the files it includes or imports, three levels deep (an unrelated struct in an
umbrella header is not part of the verdict); the subject of the rule; the bytes of a file outside the
map; and every line the verdict cited (lines that only moved are found again by
their text). The same change un-shows an open check. Comments, blank lines,
indentation and pure moves change nothing. New call sites / writers get a check
after a rebuild; a vanished one is marked gone, but a check whose file merely
dropped out of the map stays open. If any source file was edited, added or
removed since the last build, the list may miss a caller: nothing is recomputed
or shown as validated, and declaring rules and giving verdicts are blocked
until `engram build`. Notes and docs do not count; a changed or new file
outside the map is picked up without a build.

The rule's claim is `active` only while every one of its checks holds;
`model review` / `model supersede` refuse such a claim, and `model claim
--kind assumption` says that it opens no checks. Nothing here knows whether a
verdict is true: the guarantee is that every listed place was put in front of
the agent and every verdict points at code of that place that it was shown.
MCP: `engram_check_assume`, `engram_check_invariant`, `engram_check_next`,
`engram_check_resolve`, `engram_check_list`.

Not covered, and said so nowhere else: writers of C globals and of variables
in other languages (`invariant` is Solidity only); fields of namespaced storage
structs (ERC-7201); the code that calls THROUGH a stored function pointer or a
table entry (the line that stores it is listed, with that question); names
built by token pasting or strings (`CALL(buf, put)`, `getattr(m, "put")`,
`abi.encodeWithSignature("f(...)")`); a subclass constructed under a name the
map could not tie to its base; what a verdict rests on two or more steps away
(a helper of a helper), unless the verdict cites it; a C global or constant
defined in another .c file (`const size_t k_limit = 16;` is not in the map:
cite it); a same-size edit that keeps the file's modification time; files over
64 MB and binary files outside the map. Positional C table entries (`{ "get",
do_get }`) can be filed under the wrong struct field by the map itself.

## Audit: the tool hands out the work and writes the report

> Not finished yet. See "Not covered" below.

An agent asked to audit a codebase reads the familiar places and reports that
everything is fine. `engram audit` takes that sentence away. The tool walks
every function of a scope and hands the work out one task at a time, with the
code on screen. The agent only ever answers a small task. The report is written
by engram from the records, and it never calls anything read that was only
displayed.

```bash
engram audit start src/            # every function under src/ is a place to read
engram audit run --agent claude    # engram drives the agent, one card per call
engram audit report                # what was read, what is broken, what nobody looked at

engram audit next                  # by hand: the next task, with its code
engram audit answer ID ...         #          answer it
```

Three kinds of task:

- **A section**: a stretch of one file (a few functions as they stand, with
  what is above them). The agent says what each function *relies on* that the
  code does not itself make sure of, what it could *not tell*, and what *goes
  wrong*. An answer must state a rule, a question or a defect, or say with a
  line inside a function body why the code relies on nothing outside itself.
- **A check**: each "relies on" is a rule, and the [check queue](#check-queue-one-rule-one-check-per-place-that-could-break-it)
  opens one check per call line of that function. The card shows one caller.
  Verdict: holds, violated or unclear, with the line. A violated check opens a
  hypothesis. "It depends on what my own caller passes" becomes a rule one
  step up the call chain (two steps at most, and only for a real parameter).
  Callers in the program come before callers in tests.
- **A question** about code the card did not show is handed out with that
  code on screen, and answered with a line or left open.

**Reading has to be proven.** Text is cheap: a script can answer every card
with a soothing sentence. So `engram audit run` does two things by default:

- Every section is first sent with one safety check deleted from the code (a
  planted fault), on a card that is otherwise consistent. Only when the agent
  reports a defect where a careful reader would point (where the check stood,
  or further down at the line that uses what the check guarded) is the real
  section asked and its functions counted as *read on a card where a planted
  fault was located*.
  If the agent reports the same defect on the real code too, the hit counts
  for nothing. Sections in which nothing can be deleted are counted
  separately as *attention not testable*.
- Every `holds` verdict that cites a check in the caller is asked again with
  that check deleted. If the agent still says `holds`, the verdict is thrown
  out. `holds` is never accepted for callers the map cannot list.

Answers given by hand (`audit next` / `answer`) are reported as *shown and
answered, attention NOT measured*.

The report says: how many functions were read on a card where a planted
fault was located, not testable, not measured, and not read; rules stated; checks that hold, are
violated, are unclear or were not judged; what to prove or refute; what was
reported broken and later closed or changed, with the reason given; code
lines that are on no card; functions left out (tests, vendored code,
declarations without a body). When no rule and no defect was stated it says
*NOTHING WAS VERIFIED*. Its last line: *It does not say the code has no
defects.*

**Not covered.**
- **The planted-fault test is weaker than it sounds.** It checks WHERE the
  agent reports a defect, not what it says: an unrelated sentence at the right
  line passes. And one located fault counts every function of that section,
  though the fault sat in one of them. It stops an agent that does not look
  at the code; it does not prove a function was understood.
- The rules are only as good as the model that states them. A planted fault
  is a deleted bail-out check; locating it says the card was looked at, not
  that deep logic was understood.
- A `holds` that cites no deletable check (a constant argument, a type) is
  not retested; the report says how many were.
- Cost: every check is one model call, and a probed section two. A 200-line
  file with busy callers took about ninety calls in a live run. Use `--max`
  (tasks) or `--minutes`; the order is most tangled code first.
- A function longer than 4,000 lines cannot be put on a card and is reported
  as not read. Sections follow file order, so two functions that belong
  together in different files are read apart.
- What the map does not find as a function (K&R definitions, functions made
  by macros, code cut by an unbalanced `#if`) is on no card; the report
  counts those lines but cannot hand them out.
- A changed constant in a header does not send the functions that use it
  back to "not read"; a changed function body does, after `engram build`.
- A question about the section's own functions stays in the report as open;
  only a question that names other code is handed out.

## Why not graphify?

engram was built as a from-scratch answer to
[graphify](https://github.com/safishamsi/graphify), keeping its best ideas
(provenance discipline, determinism, incremental builds, community detection)
and replacing its weakest layer — retrieval. Measured on graphify's own repo
(~45k LOC), same questions, same 2000-token budget, graphify v0.9.8 in its
zero-LLM AST configuration (see [`BENCHMARK.md`](../BENCHMARK.md) for the full method):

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
python -m pytest tests/ -q        # 609 tests; some skip without
                                  #   tree-sitter or git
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

See [`DESIGN.md`](../DESIGN.md) for the full rationale and [`BENCHMARK.md`](../BENCHMARK.md) for the
head-to-head method and raw results.
