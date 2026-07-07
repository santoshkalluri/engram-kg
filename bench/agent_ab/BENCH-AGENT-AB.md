# Agent-in-the-loop localization A/B

Date: 2026-07-07. Agent: claude haiku via `claude -p`, read-only tools
(Read/Grep/Glob), repo checked out at the issue's base commit. Task: name
up to 5 files that must be edited to fix the issue (gold = files the merged
patch edited). 24 instances, 2 per repo, all 12 SWE-bench Lite repos.
Single variable: the `engram` condition prepends engram's 2000-token pack;
`bare` explores cold. Same model, tools, prompt shape, instance set.

## Results (ab_results.jsonl)

| condition | recall@5 | anyhit@5 | mean turns | mean secs | mean cost |
|---|---|---|---|---|---|
| bare | 0.92 | 0.92 | 18.6 | 67.0 | $0.162 |
| engram | 0.88 | 0.88 | **14.8** | 61.8 | **$0.140** |

Per-instance recall: 23 ties, 0 engram wins, 1 engram loss.

## Reading

1. **An agent that can explore closes the retrieval gap on recall.** The
   one-shot benchmark (BENCHMARK-SWE.md) showed engram-as-context doubling
   grep's localization; give the same model tools and time, and bare
   exploration reaches the same files. Retrieval quality converts into
   *search efficiency*, not extra recall: **-20% turns, -14% cost** at
   equal accuracy. For agent fleets, that is the economic argument, and it
   compounds per task.
2. **Grounding carries an anchoring risk (1/24).** On sympy-11400 the pack
   surfaced `trigonometric.py` (the issue discusses `sympify` of trig
   expressions); the grounded agent trusted it and stopped, while the bare
   agent explored to the true `ccode.py`. A pack is a prior, and a wrong
   prior can shorten exploration in the wrong direction. Mitigation worth
   testing: present the pack as leads, not answers ("verify before
   trusting").
3. **The bare condition is not actually bare — contamination caveat.**
   These 12 repos are heavily represented in training data; the "cold"
   agent partially navigates from memory. On a genuinely unfamiliar
   codebase the efficiency (and likely recall) gap should widen. The
   contamination-proof version of this comparison is the comprehension
   audit (grep 0.56 / engram 0.98 one-shot); an agentic version on a
   private corpus is the follow-up.

## Caveats

- n=24; the turn/cost deltas are consistent across instances but the
  recall difference is a single instance — treat recall as "no measured
  difference".
- Localization only. Resolution (does the agent produce a passing patch)
  needs the dockerized SWE-bench harness — the real headline experiment,
  infrastructure permitting.
- One agent (haiku). Stronger models explore better (bare gets stronger);
  weaker/cheaper models may depend on grounding more.
