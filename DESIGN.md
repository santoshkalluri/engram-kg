# engram — design

engram turns a folder of code + docs into a persistent, queryable knowledge graph.
It is a from-scratch answer to graphify (graphifyy 0.9.8) built to win on the axis
that matters most in practice: **retrieval quality**.

## Where graphify is weak (measured against its own source, v0.9.8)

| graphify | engram |
|---|---|
| Query = lexical trigram/IDF seed + BFS hardcoded depth 2 | BM25 + RM3 seeds → **local-push personalized PageRank** over the typed graph (multi-hop by construction) |
| Returns node labels + edge lines only | Returns **ranked source passages** (real code/doc text) with file:line citations |
| Importance = raw node degree | PPR mass + node specificity (graph-native IDF, HippoRAG-style) |
| Single indented graph.json, fully re-parsed per query | SQLite + FTS5, WAL, incremental, indexed |
| `import helper; helper.transform()` never resolved (documented gap) | Receiver-aware resolution via per-file import/alias tables |
| C/Solidity security surfaces are generic symbols | First-class C macros/prototypes/function pointers and Solidity contracts/modifiers/events |
| Docs/papers need an LLM (or agent subagents) | Deterministic doc extraction (headings/links/code-refs); LLM never required |
| ~30 tree-sitter grammar wheels as hard deps | **Zero required deps**; optional single-wheel tree-sitter backend; stdlib `ast` for Python |

## What engram keeps from graphify (its genuinely good ideas)

- Provenance discipline: every edge is `EXTRACTED | INFERRED | AMBIGUOUS` with a score
  and a source location. Resolvers bail rather than guess.
- Determinism: same corpus → same graph. Seeded clustering, stable ordering.
- Incremental builds keyed by content hash.
- Communities with plain-language labels and overlap-stable IDs; god nodes;
  report; HTML viz; MCP server.

## Pipeline

```
scan → extract (per file) → link (cross-file resolve + similarity) → store (SQLite)
     → communities (Louvain) → analyze → report / viz / export
query: seeds (FTS5 BM25 over subtoken-expanded names + chunk text)
     → RM3-style pseudo-relevance expansion
     → local-push personalized PageRank (edge weights by relation × confidence)
     → passage ranking (α·PPR + β·BM25) → token-budgeted context pack
```

## Store (SQLite, `.engram/engram.db`)

- `files(path, lang, kind, sha256, mtime, size)` — doubles as the incremental manifest
- `nodes(key, name, kind, file_id, line_start, line_end, signature, doc, community)`
- `edges(src, dst, relation, confidence, score, weight, file_id, line)`
- `chunks(node_id, file_id, line_start, line_end, text)` — the passage layer
- `node_fts(key, name, tokens, doc, path)` / `chunk_fts(text, tokens)` — FTS5, BM25
- `communities(id, label, size, cohesion, summary)`
- `graph_cache(key, stamp, payload, created)` — packed weighted adjacency cache

Subtokens: `camelCase`, `snake_case`, and path segments are pre-split into a
`tokens` column at index time; queries are expanded the same way. This gives
FTS5 the recall of a code-aware tokenizer without a custom C tokenizer.

## Retrieval (the core)

1. Query → subtokens; FTS5 over nodes and chunks → seed nodes with BM25 scores.
2. RM3-style pseudo-relevance feedback expands terms from the top seed chunks.
3. Seed weights × node specificity `1/(1+log(1+degree))` → restart vector.
4. Local-push PPR (damping 0.85) over adjacency weighted by relation type ×
   confidence score. Exact power iteration remains as a reference/global method.
5. Top nodes by PPR → their chunks, scored `α·PPR(node) + β·BM25(chunk)`.
6. Pack passages + relation evidence into a token budget with citations.

Global/abstract questions (`overview`, low seed confidence): community
summaries are used as the high-level context (LightRAG's dual-level idea,
implemented deterministically).

## Non-goals for v0.1

Embedding models (hook exists; nothing downloads by default), video/PDF
conversion, native runtime trace ingestion beyond Python, Neo4j push (Cypher
text export only), watch daemons beyond polling.
