# Approach: C + Solidity first-class, and closing the stated constraints

Decision document — approaches chosen after research, before implementation.
Each section: chosen approach, rejected alternatives, risks, test plan.

Ground truth already verified on this machine:
- `tree-sitter-language-pack` (the single optional wheel we already vendor)
  **parses Solidity, C, and C++ natively** — confirmed by parsing a real
  contract: `contract_declaration`, `function_definition`,
  `modifier_definition`, `modifier_invocation`, `event_definition`,
  `state_variable_declaration`, `inheritance_specifier`, `emit_statement`,
  `call_expression`, `member_expression`, with exact line positions.
- So **no new dependency** for either language. The work is semantics, not
  parsing.

---

## 1. Solidity as a first-class language

Contracts are small, security-critical, convention-heavy — the graph must
model *Solidity's* semantics, not "a class with methods". The entity model
follows what security tooling actually operates on (Slither's IR: contracts,
functions with visibility/mutability, modifiers, state variables, events,
inheritance — Feist et al., *Slither: A Static Analysis Framework for Smart
Contracts*, WETSEB 2019).

**Extractor** `extractors/solidity.py` — tree-sitter primary, regex floor
(contract/function/modifier/event patterns) when tree-sitter is absent:

- **nodes**: `contract` / `interface` / `library`; `function` with
  visibility+mutability in meta (`external payable`, `view`, …);
  `modifier`; `event`; `state_var`; `constructor`/`fallback`/`receive`
- **edges** (all EXTRACTED from AST):
  - `inherits` from `inheritance_specifier`; declaration order kept in meta
    (C3 linearization order decides overrides/storage questions)
  - `guarded_by`: function → modifier from `modifier_invocation` — the auth
    surface; "what does `onlyOwner` protect" becomes a one-hop query
  - `emits`: function → event from `emit_statement`
  - `calls` intra/cross-contract from `call_expression`; `reads`/`writes`
    state vars only on unambiguous identifier match — else skip, never guess
  - `imports` from `import_directive`, path-resolved like JS; unresolved →
    `ext::@openzeppelin/...` boundary nodes
- **entry points = attack surface**: every `external`/`public` function gets
  `entrypoint: "external function"` — `engram overview` on a contract repo
  *is* the audit-surface enumeration
- **Solidity-specific cautions** (deterministic, caution chunks):
  `delegatecall`, `selfdestruct`, `tx.origin`, low-level `.call{value:}`,
  `unchecked` blocks, inline `assembly`, shadowed state vars. These are the
  canonical smart-contract red flags; each becomes queryable and shows up in
  every relevant answer.

**Rejected**: `solc --ast-compact-json` (exact but needs the right compiler
version per pragma — brittle across repos); full Slither integration (heavy
dependency; we want its *entity model*, not its engine — can be an optional
ingester later).

**Risks**: grammar quirks across Solidity versions (0.4 → 0.8 syntax drift);
mitigation: extractor tests over 0.6/0.8-style fixtures, unknown nodes are
skipped not crashed.

**Tests**: fixture vault contract (inheritance + modifiers + events +
delegatecall) → assert every node kind, `guarded_by`/`emits`/`inherits`
edges, external-function entry points, delegatecall caution. Live check on a
real OpenZeppelin-based repo.

## 2. C as a first-class language

C's two hard problems are the preprocessor and pointer indirection. Plan:
solve the 90% deterministically, mark the rest AMBIGUOUS — never guess.

- **tree-sitter C extractor** (replaces the regex floor as primary when
  installed): functions with full signatures, structs/enums/typedefs/unions,
  globals, `#define` macros (object- and function-like) as `macro` nodes,
  `#include` as raw imports
- **decl/def linking**: header prototype ↔ implementation matched by
  (name, arity) — `decl_of` edge EXTRACTED when unique, AMBIGUOUS when
  multiple candidates (same rule as calls). `.h`/`.c` pairs also linked by
  the include graph. This kills the "opaque header" blindspot the audit
  found (13 opaque `.h` files in graphify's repo).
- **include resolution**: quoted includes resolved relative to the file then
  by unique basename (existing `_resolve_pathish`); `<system>` includes →
  `ext::` boundary nodes (system headers are dependencies too)
- **calls**: tree-sitter `call_expression`; **function pointers**: where the
  address is taken (`&fn` / bare `fn` in assignment/struct initializer), emit
  `references` EXTRACTED — then call sites through that pointer type become
  AMBIGUOUS candidate edges to the functions whose address was taken with a
  matching signature. This is the sound-but-incomplete middle ground; full
  pointer analysis (SVF-style Andersen analysis) is rejected as a build
  dependency far beyond scope.
- **macros**: function-like macro invocations recorded as `calls` to the
  macro node (INFERRED 0.8 — expansion not simulated)
- **optional deep backend later**: libclang ingester (`engram ingest-clang`)
  for compile-commands.json projects — exact types, real cross-TU
  resolution. Optional because it requires a working build setup; the
  tree-sitter layer must stand alone. (Same philosophy as graphify's
  optional SCIP ingest, but actually wired.)

**Tests**: fixture mini-project (header + two TUs + function pointer table +
macros) → decl/def edges, include edges, pointer-call AMBIGUOUS candidates,
macro call edge. Live check on a real C repo (e.g. a kernel driver dir).

## 3. The synonym/wording gap (retrieval)

Two-tier fix:

- **Tier 1, zero-dep, always on — RM3-style pseudo-relevance feedback**
  (Lavrenko & Croft's relevance models; RM3 is the standard variant): run
  the BM25 seed search, take the top-k seed chunks, extract their most
  distinctive co-occurring subtokens (TF-IDF against the corpus), expand the
  query with ~8 expansion terms at reduced weight, re-seed once. This is how
  "auth" reaches a module named `guardian`: they co-occur in docs, commit
  messages, and call sites even when they share no substring. Bonus: our
  graph gives a *structural* RM3 variant no text system has — expansion terms
  also drawn from the graph neighbors of the seed nodes.
- **Tier 2, optional extra — static embeddings via model2vec**
  (`engram[semantic]`): potion-base-8M is an 8–30 MB numpy-only model —
  no torch, no GPU, ~500x faster than sentence-transformers at ~92% of
  MiniLM's MTEB quality. Embed node names+docs+chunk heads at build time
  into a float16 blob table; at query time, cosine top-k merges into seeds
  via reciprocal-rank fusion with BM25. Deterministic, offline after one
  model download, and it fixes cross-language queries too.

**Rejected**: sentence-transformers (torch, GB-scale), API embeddings
(violates zero-key), embeddings as a *hard* dependency (violates zero-dep).

**Tests**: fixture where the answer shares zero subtokens with the query
("login throttling" → module named `brakes.py` whose docstring mentions
rate-limiting) — Tier 1 must find it via co-occurrence; Tier 2 A/B on the
same fixture. Guardrail: expansion must never *drop* original terms
(RM3 interpolation, original terms keep ≥60% weight).

## 4. Scale (monorepo-size graphs)

- **push-based PPR** (Andersen–Chung–Lang local push, the ACL06 algorithm):
  computes an ε-approximate personalized PageRank touching only the
  neighborhood that actually receives mass — sublinear in graph size for
  seeded queries. Replaces power iteration for query-time PPR (power
  iteration stays for global PageRank in reports, computed once per build).
  Pure Python, no dependency; queries stop scaling with graph size.
- **adjacency cache**: persist the adjacency as packed arrays in a blob
  (array module) keyed by build stamp — process start stops re-reading every
  edge row for big graphs; invalidated by build stamp change.
- **honest limits stay published**: blindspots gains a scale section (node/
  edge counts, adjacency build ms, last query ms) so degradation is visible
  before it hurts.

**Rejected**: scipy sparse (dependency for a constant factor), graph DBs
(operational burden vs SQLite's zero).

**Tests**: synthetic 200k-edge graph — push-PPR vs power iteration agree to
ε on top-20 ranks; query wall-time bounded (<300ms) while power iteration
grows linearly.

## 5. Community stability across rebuilds

Greedy overlap remap (same idea graphify ships): after Louvain, match new
communities to the previous build's by maximum member overlap (Jaccard,
ties → size), reuse matched IDs and labels, mint fresh IDs only for
genuinely new clusters. Notes/lessons that reference "community 3" stay
valid across incremental updates.

**Tests**: build, add one file, rebuild → ≥90% of nodes keep their community
ID; labels stable for matched communities.

## 6. PDF and richer documents

`engram[pdf]` optional extra using `pypdf` (pure Python): text extraction →
the existing markdown/section pipeline (pages become sections). Deliberately
deterministic-only: no OCR, no vision — scanned PDFs are *reported in
blindspots as unreadable*, not silently skipped. docx via `python-docx`
under the same extra if trivial; images stay out of scope (would require a
vision model — violates zero-LLM builds).

## 7. Runtime beyond Python

Native tracing of C / Solidity is out of scope for the tracer, but the
*ingestion* side generalizes — `OBSERVED` edges can come from any format
that records "this ran":

- **C**: `engram ingest-coverage lcov.info` — gcov/lcov line coverage marks
  functions observed-at-runtime (coverage → node meta `observed`), and
  callgrind files (`callgrind_annotate` format) carry real caller→callee
  pairs → OBSERVED edges. Both are files users already know how to produce.
- **Solidity**: Foundry/Forge trace JSON (`forge test --json` call traces)
  → OBSERVED call edges between contract functions, including cross-contract
  calls through interfaces that static analysis marks AMBIGUOUS.

Phase 2; the schema needs zero changes (same OBSERVED class, same weights).

## 8. Misc constraints from the audit list

- **tree-sitter by default**: docs + install flow recommend
  `pip install engram-kg[treesitter]` as the standard install; zero-dep
  remains supported. blindspots already nags on the regex floor.
- **demotion heuristics**: `.engramrc` (TOML) optional config for demote/
  ignore path markers, so unusual vendor dirs can be declared instead of
  guessed.
- **argument values in observe**: sample arg *types* (not values — privacy)
  for the first N calls per callee → `observed_signatures` meta. Cheap add
  during phase 2 of observe.

## Order of work

1. Solidity extractor + tests (highest new value, security-relevant)
2. C extractor + decl/def + include linking + tests
3. RM3 expansion (tier 1) + tests
4. push-PPR + adjacency cache + scale tests
5. Community stability remap + tests
6. model2vec optional extra
7. PDF extra; coverage/trace ingesters (phase 2)

Each step lands with tests green in both configurations before the next
starts; blindspots/README updated as capabilities move.