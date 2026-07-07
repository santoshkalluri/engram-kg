#!/usr/bin/env python3
"""Aggregate results.jsonl into a per-repo and overall summary table."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> None:
    rows, errors = [], []
    for line in (HERE / "results.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        (errors if "error" in r else rows).append(r)

    def agg(subset: list[dict]) -> dict:
        n = len(subset)
        if not n:
            return {}
        out = {"n": n}
        for cond in ("engram", "bm25"):
            for m in ("recall@5", "recall@10", "recall@20"):
                out[f"{cond}.{m}"] = sum(r[cond][m] for r in subset) / n
            out[f"{cond}.anyhit@10"] = sum(r[cond]["anyhit@10"] for r in subset) / n
        out["engram.budget_recall"] = sum(r["budget_recall"] for r in subset) / n
        out["build_s"] = sum(r["build_s"] for r in subset) / n
        out["query_s"] = sum(r["query_s"] for r in subset) / n
        return out

    by_repo = defaultdict(list)
    for r in rows:
        by_repo[r["repo"]].append(r)

    hdr = (f"{'repo':<28}{'n':>3} | {'eng r@5':>8}{'r@10':>6}{'r@20':>6}"
           f"{'any@10':>8}{'budget':>8} | {'bm25 r@5':>9}{'r@10':>6}{'any@10':>8}")
    print(hdr)
    print("-" * len(hdr))

    def line(name: str, a: dict) -> None:
        print(f"{name:<28}{a['n']:>3} | {a['engram.recall@5']:>8.2f}"
              f"{a['engram.recall@10']:>6.2f}{a['engram.recall@20']:>6.2f}"
              f"{a['engram.anyhit@10']:>8.2f}{a['engram.budget_recall']:>8.2f}"
              f" | {a['bm25.recall@5']:>9.2f}{a['bm25.recall@10']:>6.2f}"
              f"{a['bm25.anyhit@10']:>8.2f}")

    for repo in sorted(by_repo):
        line(repo, agg(by_repo[repo]))
    print("-" * len(hdr))
    line("OVERALL", agg(rows))
    print(f"\navg build {agg(rows)['build_s']:.1f}s, avg query "
          f"{agg(rows)['query_s']:.2f}s, errors: {len(errors)}")
    for e in errors:
        print(f"  ERROR {e['instance_id']}: {e['error'][:120]}")

    # cases where bm25 beat engram at r@10 — the interesting failures
    beats = [r for r in rows
             if r["bm25"]["recall@10"] > r["engram"]["recall@10"]]
    if beats:
        print(f"\nbm25 > engram at r@10 ({len(beats)}):")
        for r in beats:
            print(f"  {r['instance_id']}: gold={r['gold']} "
                  f"eng_top3={r['engram']['top10'][:3]}")


if __name__ == "__main__":
    main()
