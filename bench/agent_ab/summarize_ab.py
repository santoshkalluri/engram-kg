#!/usr/bin/env python3
"""Aggregate ab_results.jsonl: recall, turns, time, cost per condition."""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> None:
    rows, errors = [], []
    for line in (HERE / "ab_results.jsonl").read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            (errors if "error" in r else rows).append(r)

    hdr = (f"{'condition':<10}{'n':>4}{'recall@5':>10}{'anyhit@5':>10}"
           f"{'turns':>8}{'secs':>8}{'cost$':>9}")
    print(hdr)
    print("-" * len(hdr))
    for cond in ("bare", "engram"):
        sub = [r[cond] for r in rows if cond in r]
        n = len(sub)
        ok = [s for s in sub if s.get("turns", -1) >= 0]
        print(f"{cond:<10}{n:>4}"
              f"{sum(s['recall@5'] for s in sub) / n:>10.2f}"
              f"{sum(s['anyhit@5'] for s in sub) / n:>10.2f}"
              f"{sum(s['turns'] for s in ok) / max(len(ok), 1):>8.1f}"
              f"{sum(s['secs'] for s in ok) / max(len(ok), 1):>8.1f}"
              f"{sum(s['cost'] for s in ok) / max(len(ok), 1):>9.4f}")

    wins = sum(1 for r in rows
               if r["engram"]["recall@5"] > r["bare"]["recall@5"])
    losses = sum(1 for r in rows
                 if r["engram"]["recall@5"] < r["bare"]["recall@5"])
    print(f"\nrecall wins/ties/losses (engram vs bare): "
          f"{wins}/{len(rows) - wins - losses}/{losses}")
    if errors:
        print(f"errors: {len(errors)}")
    for r in rows:
        if r["engram"]["recall@5"] < r["bare"]["recall@5"]:
            print(f"  engram lost {r['instance_id']}: gold={r['gold']} "
                  f"engram_paths={r['engram']['paths'][:3]}")


if __name__ == "__main__":
    main()
