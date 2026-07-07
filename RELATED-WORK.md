# Related work & novelty positioning (checked online 2026-07-07)

Checked before drafting the paper. Verdict: the *tasks* are mostly
established; the *instrument suite and its findings* are the contribution.
Claims to temper, with citations to add:

## What already exists (cite, don't claim)

- **Deterministic AST graphs beat LLM-built graphs for code RAG** —
  arXiv:2601.08773 finds exactly this on Java repos (correctness, cost,
  coverage). Corroborates engram's design; retrieval alone is not novel.
  Also: CodexGraph, RepoGraph, Aider repo-map.
- **Coverage-based test impact analysis** — `pytest-testmon` implements
  per-test coverage → select affected tests. Our witnessed tier re-derives
  this mechanism inside a provenance graph. Reposition "deterministic
  predictive test selection" as TIA-equivalent; the graph integration
  (tiers + impact + epistemic status) is engineering, not invention.
- **Change-impact / test-failure prediction** — LCIP (arXiv:1512.07435)
  learns to predict which tests fail from changes (P .74 / R .85 — close
  to our numbers, via ML); ISSTA'21 continuous test-failure prediction;
  multiple patents. The task is established; our deterministic causal-gold
  + layer-ablation + LLM-in-loop method is the new part.
- **Two-channel failure propagation ≈ PIE** (Voas 1992): Execution /
  Infection / Propagation — and weak-vs-strong mutation. Our "control vs
  data channel" is PIE rediscovered in a graph-RAG setting. Cite it;
  claiming the theory as new would be a review-killer. Our contribution:
  operationalizing PIE tiers inside a retrieval pack and measuring
  whether an LLM uses them.
- **Program-output prediction** — CRUXEval; arXiv:2604.16320 shows
  frontier models near-perfect unperturbed but brittle (−20-24%) under
  perturbation. Our exec tier is this task; the new part is the context
  ablation (none/grep/graph) on never-published code plus the
  dependency-closure effect (0.50 → 0.92).
- **Mutation-based LLM evaluation** — MCT (arXiv:2401.05940), Hooda et
  al. 2024: mutate code, test model consistency. Different design from
  causal blast-radius gold, but same family; cite.
- **Uncertainty/abstention-aware RAG** — active field (SURE-RAG,
  Self-Aware RAG, 2025-26). Per-answer *provenance-mix* reporting
  (OBSERVED/EXTRACTED/INFERRED + silent layers) is a more specific,
  deterministic instantiation; position accordingly.

## What survives as the contribution

1. **The instrument suite**: an understanding ladder (locate → recall →
   simulate → modify) where every level has mechanically-generated,
   causally- or contamination-grounded gold, applied to *context systems*
   rather than models.
2. **Knowledge-layer ablation with causal gold**: the marginal value of
   static structure, runtime witnessing, test attribution, and guard
   semantics each measured on the same task (0.46 → 0.85 → 0.95 → tiered
   precision 1.00). No prior work prices each layer separately.
3. **Prior-blindness, quantified**: django (maximally memorized) priors
   score 0.08 on commit-specific facts vs 0.96 grounded — memorization
   produces confidence, not facts. Pairs with the never-published corpus
   (priors 0.20) as a contamination-controlled design.
4. **The reader-not-knower result**: model+context 0.87 vs oracle 0.99 vs
   priors 0.00; gap decomposition (interface 0.31, verbalized knowledge,
   model residual 0.12); system-discovered lessons must be verbalized
   into the pack because the model won't infer past labels.
5. **Instrument-as-suspect methodology**: 4 measurement defects found by
   adversarially iterating the instruments themselves (error-blind gold,
   stale gold, resolution bug, answer cap) — roughly equal in number to
   the real system gaps found.

## Not yet checked / next scan before submission

- exact phrase-level search for "understanding ladder"-style evaluations
- J-space/interpretability tie-in citations
- monorepo-scale graph-RAG systems (Sourcegraph Cody context engine,
  Glean-based tools) for the systems section
